########### AGGREGATED COMPONENTS AND DEPENDENCIES FOR THE MULTI CONFIG #####################
#############################################################################################

set(cereal_COMPONENT_NAMES "")
if(DEFINED cereal_FIND_DEPENDENCY_NAMES)
  list(APPEND cereal_FIND_DEPENDENCY_NAMES )
  list(REMOVE_DUPLICATES cereal_FIND_DEPENDENCY_NAMES)
else()
  set(cereal_FIND_DEPENDENCY_NAMES )
endif()

########### VARIABLES #######################################################################
#############################################################################################
set(cereal_PACKAGE_FOLDER_RELEASE "/home/qying/.conan2/p/cereab355e3d4f4ed9/p")
set(cereal_BUILD_MODULES_PATHS_RELEASE )


set(cereal_INCLUDE_DIRS_RELEASE "${cereal_PACKAGE_FOLDER_RELEASE}/include")
set(cereal_RES_DIRS_RELEASE )
set(cereal_DEFINITIONS_RELEASE )
set(cereal_SHARED_LINK_FLAGS_RELEASE )
set(cereal_EXE_LINK_FLAGS_RELEASE )
set(cereal_OBJECTS_RELEASE )
set(cereal_COMPILE_DEFINITIONS_RELEASE )
set(cereal_COMPILE_OPTIONS_C_RELEASE )
set(cereal_COMPILE_OPTIONS_CXX_RELEASE )
set(cereal_LIB_DIRS_RELEASE )
set(cereal_BIN_DIRS_RELEASE )
set(cereal_LIBRARY_TYPE_RELEASE UNKNOWN)
set(cereal_IS_HOST_WINDOWS_RELEASE 0)
set(cereal_LIBS_RELEASE )
set(cereal_SYSTEM_LIBS_RELEASE )
set(cereal_FRAMEWORK_DIRS_RELEASE )
set(cereal_FRAMEWORKS_RELEASE )
set(cereal_BUILD_DIRS_RELEASE )
set(cereal_NO_SONAME_MODE_RELEASE FALSE)


# COMPOUND VARIABLES
set(cereal_COMPILE_OPTIONS_RELEASE
    "$<$<COMPILE_LANGUAGE:CXX>:${cereal_COMPILE_OPTIONS_CXX_RELEASE}>"
    "$<$<COMPILE_LANGUAGE:C>:${cereal_COMPILE_OPTIONS_C_RELEASE}>")
set(cereal_LINKER_FLAGS_RELEASE
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,SHARED_LIBRARY>:${cereal_SHARED_LINK_FLAGS_RELEASE}>"
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,MODULE_LIBRARY>:${cereal_SHARED_LINK_FLAGS_RELEASE}>"
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:${cereal_EXE_LINK_FLAGS_RELEASE}>")


set(cereal_COMPONENTS_RELEASE )