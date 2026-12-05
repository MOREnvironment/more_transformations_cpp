cmake_minimum_required(VERSION 3.16)
project(more_transformations_cpp VERSION 1.1.0 LANGUAGES CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

option(MORE_TRANSFORMATIONS_BUILD_TESTS "Build the tests" ON)
option(MORE_TRANSFORMATIONS_WERROR "Treat compiler warnings as errors in the tests" OFF)

# Eigen 3.4 or newer. No version argument: an Eigen 5 package would refuse a 3.4 request (SameMajorVersion).
find_package(Eigen3 REQUIRED NO_MODULE)
if(DEFINED Eigen3_VERSION AND Eigen3_VERSION VERSION_LESS 3.4)
  message(FATAL_ERROR "more_transformations_cpp needs Eigen 3.4 or newer, found ${Eigen3_VERSION}")
endif()

add_library(more_transformations INTERFACE)
add_library(more_transformations::more_transformations ALIAS more_transformations)
target_compile_features(more_transformations INTERFACE cxx_std_17)
target_link_libraries(more_transformations INTERFACE Eigen3::Eigen)
target_include_directories(more_transformations INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# Data files (WMM coefficient files, the EGM96 grid): read at run time from the directory the compile definition names,
# unless the environment variable MORE_TRANSFORMATIONS_DATA or an explicit path says otherwise. A build tree uses the
# data directory of the source; an installed package uses share/more_transformations_cpp/data of its prefix
# (more_transformations_cppConfig.cmake sets the definition on the imported target, so a moved prefix still works).
set(MORE_TRANSFORMATIONS_DATA_INSTALL_DIR ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/data)
target_compile_definitions(more_transformations INTERFACE
  "$<BUILD_INTERFACE:MORE_TRANSFORMATIONS_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\">")

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY data/ DESTINATION ${MORE_TRANSFORMATIONS_DATA_INSTALL_DIR})
install(TARGETS more_transformations EXPORT more_transformations_cppTargets)
install(EXPORT more_transformations_cppTargets
  NAMESPACE more_transformations::
  DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/cmake)
configure_package_config_file(cmake/more_transformations_cppConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/more_transformations_cppConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/cmake
  PATH_VARS MORE_TRANSFORMATIONS_DATA_INSTALL_DIR)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/more_transformations_cppConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion ARCH_INDEPENDENT)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/more_transformations_cppConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/more_transformations_cppConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/cmake)

# pkg-config file. Relocatable: the prefix is found from the location of the file (share/pkgconfig of the prefix),
# so a moved or overlaid prefix still works. The variable data_dir names the installed data directory.
file(RELATIVE_PATH MORE_TRANSFORMATIONS_PC_PREFIX_REL "/${CMAKE_INSTALL_DATADIR}/pkgconfig" "/")
string(REGEX REPLACE "/$" "" MORE_TRANSFORMATIONS_PC_PREFIX_REL "${MORE_TRANSFORMATIONS_PC_PREFIX_REL}")
configure_file(cmake/more_transformations_cpp.pc.in ${CMAKE_CURRENT_BINARY_DIR}/more_transformations_cpp.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/more_transformations_cpp.pc DESTINATION ${CMAKE_INSTALL_DATADIR}/pkgconfig)

if(MORE_TRANSFORMATIONS_BUILD_TESTS)
  include(CTest)
  if(BUILD_TESTING)
    add_subdirectory(tests)
  endif()
endif()
