########### AGGREGATED COMPONENTS AND DEPENDENCIES FOR THE MULTI CONFIG #####################
#############################################################################################

list(APPEND arrow_COMPONENT_NAMES Arrow::arrow_shared)
list(REMOVE_DUPLICATES arrow_COMPONENT_NAMES)
if(DEFINED arrow_FIND_DEPENDENCY_NAMES)
  list(APPEND arrow_FIND_DEPENDENCY_NAMES )
  list(REMOVE_DUPLICATES arrow_FIND_DEPENDENCY_NAMES)
else()
  set(arrow_FIND_DEPENDENCY_NAMES )
endif()

########### VARIABLES #######################################################################
#############################################################################################
set(arrow_PACKAGE_FOLDER_RELEASE "/home/qying/.conan2/p/b/arrow403b7634b21df/p")
set(arrow_BUILD_MODULES_PATHS_RELEASE )


set(arrow_INCLUDE_DIRS_RELEASE "${arrow_PACKAGE_FOLDER_RELEASE}/include")
set(arrow_RES_DIRS_RELEASE )
set(arrow_DEFINITIONS_RELEASE )
set(arrow_SHARED_LINK_FLAGS_RELEASE )
set(arrow_EXE_LINK_FLAGS_RELEASE )
set(arrow_OBJECTS_RELEASE )
set(arrow_COMPILE_DEFINITIONS_RELEASE )
set(arrow_COMPILE_OPTIONS_C_RELEASE )
set(arrow_COMPILE_OPTIONS_CXX_RELEASE )
set(arrow_LIB_DIRS_RELEASE "${arrow_PACKAGE_FOLDER_RELEASE}/lib")
set(arrow_BIN_DIRS_RELEASE "${arrow_PACKAGE_FOLDER_RELEASE}/bin")
set(arrow_LIBRARY_TYPE_RELEASE SHARED)
set(arrow_IS_HOST_WINDOWS_RELEASE 0)
set(arrow_LIBS_RELEASE arrow)
set(arrow_SYSTEM_LIBS_RELEASE )
set(arrow_FRAMEWORK_DIRS_RELEASE )
set(arrow_FRAMEWORKS_RELEASE )
set(arrow_BUILD_DIRS_RELEASE )
set(arrow_NO_SONAME_MODE_RELEASE FALSE)


# COMPOUND VARIABLES
set(arrow_COMPILE_OPTIONS_RELEASE
    "$<$<COMPILE_LANGUAGE:CXX>:${arrow_COMPILE_OPTIONS_CXX_RELEASE}>"
    "$<$<COMPILE_LANGUAGE:C>:${arrow_COMPILE_OPTIONS_C_RELEASE}>")
set(arrow_LINKER_FLAGS_RELEASE
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,SHARED_LIBRARY>:${arrow_SHARED_LINK_FLAGS_RELEASE}>"
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,MODULE_LIBRARY>:${arrow_SHARED_LINK_FLAGS_RELEASE}>"
    "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:${arrow_EXE_LINK_FLAGS_RELEASE}>")


set(arrow_COMPONENTS_RELEASE Arrow::arrow_shared)
########### COMPONENT Arrow::arrow_shared VARIABLES ############################################

set(arrow_Arrow_arrow_shared_INCLUDE_DIRS_RELEASE "${arrow_PACKAGE_FOLDER_RELEASE}/include")
set(arrow_Arrow_arrow_shared_LIB_DIRS_RELEASE "${arrow_PACKAGE_FOLDER_RELEASE}/lib")
set(arrow_Arrow_arrow_shared_BIN_DIRS_RELEASE "${arrow_PACKAGE_FOLDER_RELEASE}/bin")
set(arrow_Arrow_arrow_shared_LIBRARY_TYPE_RELEASE SHARED)
set(arrow_Arrow_arrow_shared_IS_HOST_WINDOWS_RELEASE 0)
set(arrow_Arrow_arrow_shared_RES_DIRS_RELEASE )
set(arrow_Arrow_arrow_shared_DEFINITIONS_RELEASE )
set(arrow_Arrow_arrow_shared_OBJECTS_RELEASE )
set(arrow_Arrow_arrow_shared_COMPILE_DEFINITIONS_RELEASE )
set(arrow_Arrow_arrow_shared_COMPILE_OPTIONS_C_RELEASE "")
set(arrow_Arrow_arrow_shared_COMPILE_OPTIONS_CXX_RELEASE "")
set(arrow_Arrow_arrow_shared_LIBS_RELEASE arrow)
set(arrow_Arrow_arrow_shared_SYSTEM_LIBS_RELEASE )
set(arrow_Arrow_arrow_shared_FRAMEWORK_DIRS_RELEASE )
set(arrow_Arrow_arrow_shared_FRAMEWORKS_RELEASE )
set(arrow_Arrow_arrow_shared_DEPENDENCIES_RELEASE )
set(arrow_Arrow_arrow_shared_SHARED_LINK_FLAGS_RELEASE )
set(arrow_Arrow_arrow_shared_EXE_LINK_FLAGS_RELEASE )
set(arrow_Arrow_arrow_shared_NO_SONAME_MODE_RELEASE FALSE)

# COMPOUND VARIABLES
set(arrow_Arrow_arrow_shared_LINKER_FLAGS_RELEASE
        $<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,SHARED_LIBRARY>:${arrow_Arrow_arrow_shared_SHARED_LINK_FLAGS_RELEASE}>
        $<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,MODULE_LIBRARY>:${arrow_Arrow_arrow_shared_SHARED_LINK_FLAGS_RELEASE}>
        $<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:${arrow_Arrow_arrow_shared_EXE_LINK_FLAGS_RELEASE}>
)
set(arrow_Arrow_arrow_shared_COMPILE_OPTIONS_RELEASE
    "$<$<COMPILE_LANGUAGE:CXX>:${arrow_Arrow_arrow_shared_COMPILE_OPTIONS_CXX_RELEASE}>"
    "$<$<COMPILE_LANGUAGE:C>:${arrow_Arrow_arrow_shared_COMPILE_OPTIONS_C_RELEASE}>")