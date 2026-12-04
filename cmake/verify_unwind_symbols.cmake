# Fails when a name in EXCEPTION_CATCHING_ALLOWED is not a function the archive
# defines: a renamed, re-signed or inlined function silently loses its unwind.
file(READ "${ALLOWED_FILE}" allowed)
string(REGEX MATCHALL "'[^']*${FILTER}[^']*'" names "${allowed}")
if (NOT names)
    message(FATAL_ERROR "EXCEPTION_CATCHING_ALLOWED names no '${FILTER}' function")
endif()
execute_process(COMMAND "${NM}" --defined-only "${ARCHIVE}"
    OUTPUT_VARIABLE symbols RESULT_VARIABLE result ERROR_VARIABLE diagnostics)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "Could not list ${ARCHIVE}: ${diagnostics}")
endif()
foreach(name IN LISTS names)
    string(REPLACE "'" "" name "${name}")
    string(FIND "${symbols}" " ${name}\n" index)
    if (index EQUAL -1)
        message(FATAL_ERROR "EXCEPTION_CATCHING_ALLOWED names ${name}, which ${ARCHIVE} does not define")
    endif()
endforeach()
