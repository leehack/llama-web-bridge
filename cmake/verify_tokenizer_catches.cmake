function(llamadart_check_tokenizer_catches source)
    file(STRINGS "${LLAMA_CPP_DIR}/src/${source}" lines REGEX "(^|[ }\t])catch[ \t]*\\(")
    set(actual)
    foreach(line IN LISTS lines)
        string(STRIP "${line}" line)
        list(APPEND actual "${line}")
    endforeach()
    if(NOT "${actual}" STREQUAL "${ARGN}")
        message(FATAL_ERROR "Tokenizer catches changed in ${source}; re-audit EXCEPTION_CATCHING_ALLOWED. Found: ${actual}")
    endif()
endfunction()

# UGM NFC fallback. The UTF-8 decoder repairs malformed input and rejects
# code points above U+10FFFF, so re-encoding the NFC output cannot throw
# std::invalid_argument at this pin. The remaining handlers recover during
# UGM prefix normalization, SPM newline lookup, and byte-BPE decoding.
llamadart_check_tokenizer_catches(llama-vocab.cpp
    "} catch (const std::invalid_argument &) {"
    "} catch (std::invalid_argument & /*ex*/) {"
    "} catch (const std::exception & e) {"
    "} catch (const std::out_of_range & /*e*/) {")

# The UTF-8 decoder repairs invalid input. The pre-tokenizer engine builds
# its patterns when the vocabulary loads and lets construction errors propagate.
llamadart_check_tokenizer_catches(unicode.cpp
    "catch (const std::invalid_argument & /*ex*/) {")
llamadart_check_tokenizer_catches(llama-vocab-regex.cpp)
