# clang-format 与 clang-tidy 都是必需工具（D13）。
# 本文件在 find_package 与 FetchContent 之前 include，因此缺工具时立即失败、不需要联网。

find_program(HECTOR_CLANG_FORMAT_EXE NAMES clang-format)
if(NOT HECTOR_CLANG_FORMAT_EXE OR NOT EXISTS "${HECTOR_CLANG_FORMAT_EXE}")
  message(FATAL_ERROR "clang-format not found: run 'brew install clang-format'")
endif()

# Homebrew 的 llvm 是 keg-only，clang-tidy 不在 PATH 中。
find_program(HECTOR_CLANG_TIDY_EXE NAMES clang-tidy
  PATHS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin)
if(NOT HECTOR_CLANG_TIDY_EXE OR NOT EXISTS "${HECTOR_CLANG_TIDY_EXE}")
  message(FATAL_ERROR "clang-tidy not found: run 'brew install llvm'")
endif()

# 静态检查基于模块编译命令，头文件随包含它们的翻译单元检查。
foreach(dir src tests bench)
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/${dir}/*.cppm"
    "${PROJECT_SOURCE_DIR}/${dir}/*.cpp"
    "${PROJECT_SOURCE_DIR}/${dir}/*.h")
  list(APPEND HECTOR_FORMAT_SOURCES ${sources})
endforeach()
list(FILTER HECTOR_FORMAT_SOURCES EXCLUDE REGEX "/tests/build/fixtures/")
set(HECTOR_TIDY_SOURCES ${HECTOR_FORMAT_SOURCES})
list(FILTER HECTOR_TIDY_SOURCES EXCLUDE REGEX "[.]h$")

function(hector_add_quality_targets)
  add_custom_target(hector_format_check
    COMMAND "${HECTOR_CLANG_FORMAT_EXE}" --dry-run --Werror ${HECTOR_FORMAT_SOURCES}
    VERBATIM)

  # 每个编译单元单独分析，避免跨文件复用模块的 AST。先生成协议头和模块映射。
  add_custom_target(hector_tidy_check)
  foreach(source IN LISTS HECTOR_TIDY_SOURCES)
    file(RELATIVE_PATH relative "${PROJECT_SOURCE_DIR}" "${source}")
    string(MAKE_C_IDENTIFIER "tidy_${relative}" target)
    add_custom_target(${target}
      COMMAND "${HECTOR_CLANG_TIDY_EXE}" -p "${PROJECT_BINARY_DIR}" --quiet "${source}"
      DEPENDS hector_tests hector_distance_tests hector_server_tests hector_bench hectord hector_eval hector_eval_tests
      VERBATIM)
    add_dependencies(hector_tidy_check ${target})
  endforeach()
endfunction()
