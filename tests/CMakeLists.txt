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
