########### AGGREGATED COMPONENTS AND DEPENDENCIES FOR THE MULTI CONFIG #####################
#############################################################################################

set(xtensor_COMPONENT_NAMES "")
if(DEFINED xtensor_FIND_DEPENDENCY_NAMES)
  list(APPEND xtensor_FIND_DEPENDENCY_NAMES xtl nlohmann_json xsimd)
  list(REMOVE_DUPLICATES xtensor_FIND_DEPENDENCY_NAMES)
else()
  set(xtensor_FIND_DEPENDENCY_NAMES xtl nlohmann_json xsimd)
endif()
set(xtl_FIND_MODE "NO_MODULE")
set(nlohmann_json_FIND_MODE "NO_MODULE")
set(xsimd_FIND_MODE "NO_MODULE")

########### VARIABLES #######################################################################
#############################################################################################
set(xtensor_PACKAGE_FOLDER_RELEASE "/home/qying/.conan2/p/xtens471ca64106fe3/p")
set(xtensor_BUILD_MODULES_PATHS_RELEASE )


set(xtensor_INCLUDE_DIRS_RELEASE "${xtensor_PACKAGE_FOLDER_RELEASE}/include")
set(xtensor_RES_DIRS_RELEASE )
set(xtensor_DEFINITIONS_RELEASE "-DXTENSOR_USE_XSIMD")
set(xtensor_SHARED_LINK_FLAGS_RELEASE )
set(xtensor_EXE_LINK_FLAGS_RELEASE )
set(xtensor_OBJECTS_RELEASE )
set(xtensor_COMPILE_DEFINITIONS_RELEASE "XTENSOR_USE_XSIMD")
set(xtensor_COMPILE_OPTIONS_C_RELEASE )
set(xtensor_COMPILE_OPTIONS_CXX_RELEASE )
set(xtensor_LIB_DIRS_RELEASE )
set(xtensor_BIN_DIRS_RELEASE )
set(xtensor_LIBRARY_TYPE_RELEASE UNKNOWN)
set(xtensor_IS_HOST_WINDOWS_RELEASE 0)
set(xtensor_LIBS_RELEASE )
set(xtensor_SYSTEM_LIBS_RELEASE )
set(xtensor_FRAMEWORK_DIRS_RELEASE )
set(xtensor_FRAMEWORKS_RELEASE )
set(xtensor_BUILD_DIRS_RELEASE )
set(xtensor_NO_SONAME_MODE_RELEASE FALSE)


# COMPOUND VARIABLES
set(xtensor_COMPILE_OPTIONS_RELEASE
    "$<$<COMPILE_LANGUAGE:CXX>:${xtensor_COMPILE_OPTIONS_CXX_RELEASE}>"
    "$<$<COMPILE_LANGUAGE:C>:${xtensor_COMPILE_OPTIONS_C_RELEASE}>")
set(xtensor_LINKER_FLAGS_RELEASE
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,SHARED_LIBRARY>:${xtensor_SHARED_LINK_FLAGS_RELEASE}>"
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,MODULE_LIBRARY>:${xtensor_SHARED_LINK_FLAGS_RELEASE}>"
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:${xtensor_EXE_LINK_FLAGS_RELEASE}>")


set(xtensor_COMPONENTS_RELEASE )