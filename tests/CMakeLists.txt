add_executable(test_idealloc test_idealloc.cpp)
target_link_libraries(test_idealloc PRIVATE idealloc::idealloc)
add_test(NAME test_idealloc COMMAND test_idealloc)

add_executable(test_trace test_trace.cpp)
target_link_libraries(test_trace PRIVATE idealloc::idealloc)
add_test(NAME test_trace COMMAND test_trace)
