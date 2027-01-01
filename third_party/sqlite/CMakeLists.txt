# Options SQLite recommends for an application that loads no extensions
# (https://sqlite.org/compile.html#recommended_compile_time_options).
add_library(ninfer_sqlite STATIC sqlite3.c)
target_include_directories(ninfer_sqlite SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(ninfer_sqlite PRIVATE
  SQLITE_DQS=0
  SQLITE_THREADSAFE=1
  SQLITE_DEFAULT_MEMSTATUS=0
  SQLITE_DEFAULT_WAL_SYNCHRONOUS=1
  SQLITE_LIKE_DOESNT_MATCH_BLOBS
  SQLITE_MAX_EXPR_DEPTH=0
  SQLITE_OMIT_DEPRECATED
  SQLITE_OMIT_LOAD_EXTENSION
  SQLITE_OMIT_SHARED_CACHE)
target_link_libraries(ninfer_sqlite PRIVATE Threads::Threads)
