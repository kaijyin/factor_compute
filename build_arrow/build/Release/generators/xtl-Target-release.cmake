# Avoid multiple calls to find_package to append duplicated properties to the targets
include_guard()########### VARIABLES #######################################################################
#############################################################################################
set(xtl_FRAMEWORKS_FOUND_RELEASE "") # Will be filled later
conan_find_apple_frameworks(xtl_FRAMEWORKS_FOUND_RELEASE "${xtl_FRAMEWORKS_RELEASE}" "${xtl_FRAMEWORK_DIRS_RELEASE}")

set(xtl_LIBRARIES_TARGETS "") # Will be filled later


######## Create an interface target to contain all the dependencies (frameworks, system and conan deps)
if(NOT TARGET xtl_DEPS_TARGET)
    add_library(xtl_DEPS_TARGET INTERFACE IMPORTED)
endif()

set_property(TARGET xtl_DEPS_TARGET
             APPEND PROPERTY INTERFACE_LINK_LIBRARIES
             $<$<CONFIG:Release>:${xtl_FRAMEWORKS_FOUND_RELEASE}>
             $<$<CONFIG:Release>:${xtl_SYSTEM_LIBS_RELEASE}>
             $<$<CONFIG:Release>:>)

####### Find the libraries declared in cpp_info.libs, create an IMPORTED target for each one and link the
####### xtl_DEPS_TARGET to all of them
conan_package_library_targets("${xtl_LIBS_RELEASE}"    # libraries
                              "${xtl_LIB_DIRS_RELEASE}" # package_libdir
                              "${xtl_BIN_DIRS_RELEASE}" # package_bindir
                              "${xtl_LIBRARY_TYPE_RELEASE}"
                              "${xtl_IS_HOST_WINDOWS_RELEASE}"
                              xtl_DEPS_TARGET
                              xtl_LIBRARIES_TARGETS  # out_libraries_targets
                              "_RELEASE"
                              "xtl"    # package_name
                              "${xtl_NO_SONAME_MODE_RELEASE}")  # soname

# FIXME: What is the result of this for multi-config? All configs adding themselves to path?
set(CMAKE_MODULE_PATH ${xtl_BUILD_DIRS_RELEASE} ${CMAKE_MODULE_PATH})

########## GLOBAL TARGET PROPERTIES Release ########################################
    set_property(TARGET xtl
                 APPEND PROPERTY INTERFACE_LINK_LIBRARIES
                 $<$<CONFIG:Release>:${xtl_OBJECTS_RELEASE}>
                 $<$<CONFIG:Release>:${xtl_LIBRARIES_TARGETS}>
                 )

    if("${xtl_LIBS_RELEASE}" STREQUAL "")
        # If the package is not declaring any "cpp_info.libs" the package deps, system libs,
        # frameworks etc are not linked to the imported targets and we need to do it to the
        # global target
        set_property(TARGET xtl
                     APPEND PROPERTY INTERFACE_LINK_LIBRARIES
                     xtl_DEPS_TARGET)
    endif()

    set_property(TARGET xtl
                 APPEND PROPERTY INTERFACE_LINK_OPTIONS
                 $<$<CONFIG:Release>:${xtl_LINKER_FLAGS_RELEASE}>)
    set_property(TARGET xtl
                 APPEND PROPERTY INTERFACE_INCLUDE_DIRECTORIES
                 $<$<CONFIG:Release>:${xtl_INCLUDE_DIRS_RELEASE}>)
    # Necessary to find LINK shared libraries in Linux
    set_property(TARGET xtl
                 APPEND PROPERTY INTERFACE_LINK_DIRECTORIES
                 $<$<CONFIG:Release>:${xtl_LIB_DIRS_RELEASE}>)
    set_property(TARGET xtl
                 APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS
                 $<$<CONFIG:Release>:${xtl_COMPILE_DEFINITIONS_RELEASE}>)
    set_property(TARGET xtl
                 APPEND PROPERTY INTERFACE_COMPILE_OPTIONS
                 $<$<CONFIG:Release>:${xtl_COMPILE_OPTIONS_RELEASE}>)

########## For the modules (FindXXX)
set(xtl_LIBRARIES_RELEASE xtl)
