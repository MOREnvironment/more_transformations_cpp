find_package(GTest REQUIRED)
find_package(Threads REQUIRED)

set(MORE_TRANSFORMATIONS_TEST_MODULES angles rotations euler quaternion frames linalg pose rigid_body attitude_determination constants ecef flat_earth utm geodesic magnetic geoid)

foreach(module IN LISTS MORE_TRANSFORMATIONS_TEST_MODULES)
  add_executable(test_${module} test_${module}.cpp)
  target_link_libraries(test_${module} PRIVATE more_transformations::more_transformations GTest::gtest GTest::gtest_main Threads::Threads)
  target_compile_definitions(test_${module} PRIVATE MORE_TRANSFORMATIONS_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
  target_compile_options(test_${module} PRIVATE -Wall -Wextra -Wpedantic $<$<BOOL:${MORE_TRANSFORMATIONS_WERROR}>:-Werror>)
  add_test(NAME ${module} COMMAND test_${module})
endforeach()

# Compile-fail check (no framework of its own): a fixed 2 x 3 matrix is not a vector argument of the frames functions.
# Two targets of one source, built on demand by ctest: the control with a 6-vector must build, the other must stop on the
# static assertion of the library. The expected message makes a compile error of another kind fail the check.
add_executable(frames_vector_shape_accepted EXCLUDE_FROM_ALL compile_fail/frames_vector_shape.cpp)
target_link_libraries(frames_vector_shape_accepted PRIVATE more_transformations::more_transformations)
target_compile_definitions(frames_vector_shape_accepted PRIVATE MORE_TRANSFORMATIONS_SHAPE_OK)
add_executable(frames_vector_shape_refused EXCLUDE_FROM_ALL compile_fail/frames_vector_shape.cpp)
target_link_libraries(frames_vector_shape_refused PRIVATE more_transformations::more_transformations)
add_test(NAME frames_vector_shape_accepted
         COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target frames_vector_shape_accepted)
add_test(NAME frames_vector_shape_refused
         COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target frames_vector_shape_refused)
set_tests_properties(frames_vector_shape_accepted frames_vector_shape_refused PROPERTIES RESOURCE_LOCK compile_fail)
set_tests_properties(frames_vector_shape_refused PROPERTIES PASS_REGULAR_EXPRESSION "a vector of 3 or 6 elements is required")
