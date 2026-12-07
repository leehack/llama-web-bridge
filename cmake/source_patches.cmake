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
