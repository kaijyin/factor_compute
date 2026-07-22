########### AGGREGATED COMPONENTS AND DEPENDENCIES FOR THE MULTI CONFIG #####################
#############################################################################################

set(xsimd_COMPONENT_NAMES "")
if(DEFINED xsimd_FIND_DEPENDENCY_NAMES)
  list(APPEND xsimd_FIND_DEPENDENCY_NAMES )
  list(REMOVE_DUPLICATES xsimd_FIND_DEPENDENCY_NAMES)
else()
  set(xsimd_FIND_DEPENDENCY_NAMES )
endif()

########### VARIABLES #######################################################################
#############################################################################################
set(xsimd_PACKAGE_FOLDER_RELEASE "/home/qying/.conan2/p/xsimd3add287c71b71/p")
set(xsimd_BUILD_MODULES_PATHS_RELEASE )


set(xsimd_INCLUDE_DIRS_RELEASE "${xsimd_PACKAGE_FOLDER_RELEASE}/include")
set(xsimd_RES_DIRS_RELEASE )
set(xsimd_DEFINITIONS_RELEASE )
set(xsimd_SHARED_LINK_FLAGS_RELEASE )
set(xsimd_EXE_LINK_FLAGS_RELEASE )
set(xsimd_OBJECTS_RELEASE )
set(xsimd_COMPILE_DEFINITIONS_RELEASE )
set(xsimd_COMPILE_OPTIONS_C_RELEASE )
set(xsimd_COMPILE_OPTIONS_CXX_RELEASE )
set(xsimd_LIB_DIRS_RELEASE )
set(xsimd_BIN_DIRS_RELEASE )
set(xsimd_LIBRARY_TYPE_RELEASE UNKNOWN)
set(xsimd_IS_HOST_WINDOWS_RELEASE 0)
set(xsimd_LIBS_RELEASE )
set(xsimd_SYSTEM_LIBS_RELEASE )
set(xsimd_FRAMEWORK_DIRS_RELEASE )
set(xsimd_FRAMEWORKS_RELEASE )
set(xsimd_BUILD_DIRS_RELEASE )
set(xsimd_NO_SONAME_MODE_RELEASE FALSE)


# COMPOUND VARIABLES
set(xsimd_COMPILE_OPTIONS_RELEASE
    "$<$<COMPILE_LANGUAGE:CXX>:${xsimd_COMPILE_OPTIONS_CXX_RELEASE}>"
    "$<$<COMPILE_LANGUAGE:C>:${xsimd_COMPILE_OPTIONS_C_RELEASE}>")
set(xsimd_LINKER_FLAGS_RELEASE
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,SHARED_LIBRARY>:${xsimd_SHARED_LINK_FLAGS_RELEASE}>"
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,MODULE_LIBRARY>:${xsimd_SHARED_LINK_FLAGS_RELEASE}>"
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:${xsimd_EXE_LINK_FLAGS_RELEASE}>")


set(xsimd_COMPONENTS_RELEASE )