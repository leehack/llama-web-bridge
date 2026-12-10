# Applies a carried patch series (scripts/build/source_patches.mjs) to an
# upstream checkout without editing it: each patched translation unit, and
# each includer of a patched header, compiles from <output_dir> instead.
function(llamadart_apply_source_patches label tool upstream_dir patches_dir output_dir mode)
    find_program(LLAMADART_PATCH_NODE node REQUIRED)
    file(GLOB patch_files CONFIGURE_DEPENDS "${patches_dir}/*.patch")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${patches_dir}/series.json" ${patch_files} "${tool}"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../scripts/build/source_patches.mjs")

    execute_process(
        COMMAND "${LLAMADART_PATCH_NODE}" "${tool}" ${mode}
            configure "${upstream_dir}" "${patches_dir}" "${output_dir}"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE configuration
        ERROR_VARIABLE diagnostics
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if (NOT result STREQUAL "0")
        message(FATAL_ERROR "Could not apply ${label} patches:\n${diagnostics}")
    endif()
    if (diagnostics)
        message(WARNING "${diagnostics}")
    endif()

    string(JSON source_count LENGTH "${configuration}" sources)
    set(index 0)
    while (index LESS source_count)
        string(JSON relative GET "${configuration}" sources "${index}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${upstream_dir}/${relative}")
        math(EXPR index "${index} + 1")
    endwhile()

    string(JSON replacement_count LENGTH "${configuration}" replacements)
    set(index 0)
    while (index LESS replacement_count)
        string(JSON relative GET "${configuration}" replacements "${index}" relative)
        string(JSON target GET "${configuration}" replacements "${index}" target)
        llamadart_replace_patched_source("${label}" "${target}" "${upstream_dir}" "${relative}" "${output_dir}")
        math(EXPR index "${index} + 1")
    endwhile()

    string(JSON shader_count LENGTH "${configuration}" webgpuShaders)
    if (shader_count GREATER 0)
        set(shaders "")
        set(index 0)
        while (index LESS shader_count)
            string(JSON relative GET "${configuration}" webgpuShaders "${index}")
            list(APPEND shaders "${output_dir}/${relative}")
            math(EXPR index "${index} + 1")
        endwhile()
        llamadart_embed_patched_webgpu_shaders("${upstream_dir}" "${output_dir}" ${shaders})
    endif()

    set(satisfied_patches "")
    string(JSON patch_count LENGTH "${configuration}" satisfiedPatches)
    set(index 0)
    while (index LESS patch_count)
        string(JSON patch GET "${configuration}" satisfiedPatches "${index}")
        list(APPEND satisfied_patches "${patch}")
        math(EXPR index "${index} + 1")
    endwhile()
    set(LLAMADART_SATISFIED_PATCHES "${satisfied_patches}" PARENT_SCOPE)
endfunction()

function(llamadart_embed_patched_webgpu_shaders upstream_dir output_dir)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(shader_dir "${upstream_dir}/ggml/src/ggml-webgpu/wgsl-shaders")
    set(embed_script "${shader_dir}/embed_wgsl.py")
    file(GLOB shader_inputs CONFIGURE_DEPENDS "${shader_dir}/*.wgsl" "${shader_dir}/*.tmpl")
    set(staged_dir "${output_dir}/webgpu-inputs")
    set(header_dir "${output_dir}/webgpu-generated")
    set(header "${header_dir}/ggml-wgsl-shaders.hpp")
    set(inputs "${output_dir}/webgpu-inputs.txt")
    file(GENERATE OUTPUT "${inputs}" CONTENT "${shader_inputs}\n${ARGN}\n")
    add_custom_command(OUTPUT "${header}"
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${staged_dir}"
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "${shader_dir}" "${staged_dir}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${ARGN} "${staged_dir}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${header_dir}"
        COMMAND "${CMAKE_COMMAND}" -E env PYTHONIOENCODING=utf-8 "${Python3_EXECUTABLE}"
            "${embed_script}" --input_dir "${staged_dir}" --output_file "${header}"
        DEPENDS "${embed_script}" "${inputs}" ${shader_inputs} ${ARGN}
        VERBATIM)
    add_custom_target(llamadart_generate_patched_webgpu_shaders DEPENDS "${header}")
    add_dependencies(ggml-webgpu llamadart_generate_patched_webgpu_shaders)
    # The upstream target also generates this header from its original shaders.
    target_include_directories(ggml-webgpu BEFORE PRIVATE "${header_dir}")
endfunction()

function(llamadart_replace_patched_source label target upstream_dir relative output_dir)
    set(original "${upstream_dir}/${relative}")
    if (NOT TARGET "${target}")
        message(FATAL_ERROR "${label} patches: ${target} does not exist for ${relative}")
    endif()
    get_target_property(source_dir "${target}" SOURCE_DIR)
    get_target_property(sources "${target}" SOURCES)
    set(matches 0)
    set(replacements "")
    foreach(source IN LISTS sources)
        if (NOT source MATCHES "^\\$<")
            get_filename_component(absolute "${source}" ABSOLUTE BASE_DIR "${source_dir}")
            if (absolute STREQUAL original)
                set(source "${output_dir}/${relative}")
                math(EXPR matches "${matches} + 1")
            endif()
        endif()
        list(APPEND replacements "${source}")
    endforeach()
    if (NOT matches EQUAL 1)
        message(FATAL_ERROR "${label} patches: ${target} must compile ${relative} exactly once (found ${matches})")
    endif()
    set_property(TARGET "${target}" PROPERTY SOURCES "${replacements}")
    # A unity build would compile the copy inside another file's translation
    # unit and drop the options that apply to it alone.
    set_source_files_properties("${output_dir}/${relative}"
        DIRECTORY "${source_dir}" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    # The relocated source no longer finds its private headers next to itself.
    get_filename_component(original_dir "${original}" DIRECTORY)
    target_include_directories("${target}" BEFORE PRIVATE "${original_dir}")
    message(STATUS "${label} patches: ${target} compiles patched ${relative}")
endfunction()

function(llamadart_verify_source_patches marker_target tool upstream_dir mode target)
    add_custom_target("${marker_target}" ALL
        COMMAND "${LLAMADART_PATCH_NODE}" "${tool}" ${mode} verify "${upstream_dir}"
            "$<TARGET_FILE_DIR:${target}>/$<TARGET_FILE_BASE_NAME:${target}>.wasm"
        DEPENDS "${target}"
        VERBATIM)
endfunction()
