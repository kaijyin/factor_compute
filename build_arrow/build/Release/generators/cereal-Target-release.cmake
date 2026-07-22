# Avoid multiple calls to find_package to append duplicated properties to the targets
include_guard()########### VARIABLES #######################################################################
#############################################################################################
set(cereal_FRAMEWORKS_FOUND_RELEASE "") # Will be filled later
conan_find_apple_frameworks(cereal_FRAMEWORKS_FOUND_RELEASE "${cereal_FRAMEWORKS_RELEASE}" "${cereal_FRAMEWORK_DIRS_RELEASE}")

set(cereal_LIBRARIES_TARGETS "") # Will be filled later


######## Create an interface target to contain all the dependencies (frameworks, system and conan deps)
if(NOT TARGET cereal_DEPS_TARGET)
    add_library(cereal_DEPS_TARGET INTERFACE IMPORTED)
endif()

set_property(TARGET cereal_DEPS_TARGET
             APPEND PROPERTY INTERFACE_LINK_LIBRARIES
             $<$<CONFIG:Release>:${cereal_FRAMEWORKS_FOUND_RELEASE}>
             $<$<CONFIG:Release>:${cereal_SYSTEM_LIBS_RELEASE}>
             $<$<CONFIG:Release>:>)

####### Find the libraries declared in cpp_info.libs, create an IMPORTED target for each one and link the
####### cereal_DEPS_TARGET to all of them
conan_package_library_targets("${cereal_LIBS_RELEASE}"    # libraries
                              "${cereal_LIB_DIRS_RELEASE}" # package_libdir
                              "${cereal_BIN_DIRS_RELEASE}" # package_bindir
                              "${cereal_LIBRARY_TYPE_RELEASE}"
                              "${cereal_IS_HOST_WINDOWS_RELEASE}"
                              cereal_DEPS_TARGET
                              cereal_LIBRARIES_TARGETS  # out_libraries_targets
                              "_RELEASE"
                              "cereal"    # package_name
                              "${cereal_NO_SONAME_MODE_RELEASE}")  # soname

# FIXME: What is the result of this for multi-config? All configs adding themselves to path?
set(CMAKE_MODULE_PATH ${cereal_BUILD_DIRS_RELEASE} ${CMAKE_MODULE_PATH})

########## GLOBAL TARGET PROPERTIES Release ########################################
    set_property(TARGET cereal::cereal
                 APPEND PROPERTY INTERFACE_LINK_LIBRARIES
                 $<$<CONFIG:Release>:${cereal_OBJECTS_RELEASE}>
                 $<$<CONFIG:Release>:${cereal_LIBRARIES_TARGETS}>
                 )

    if("${cereal_LIBS_RELEASE}" STREQUAL "")
        # If the package is not declaring any "cpp_info.libs" the package deps, system libs,
        # frameworks etc are not linked to the imported targets and we need to do it to the
        # global target
        set_property(TARGET cereal::cereal
                     APPEND PROPERTY INTERFACE_LINK_LIBRARIES
                     cereal_DEPS_TARGET)
    endif()

    set_property(TARGET cereal::cereal
                 APPEND PROPERTY INTERFACE_LINK_OPTIONS
                 $<$<CONFIG:Release>:${cereal_LINKER_FLAGS_RELEASE}>)
    set_property(TARGET cereal::cereal
                 APPEND PROPERTY INTERFACE_INCLUDE_DIRECTORIES
                 $<$<CONFIG:Release>:${cereal_INCLUDE_DIRS_RELEASE}>)
    # Necessary to find LINK shared libraries in Linux
    set_property(TARGET cereal::cereal
                 APPEND PROPERTY INTERFACE_LINK_DIRECTORIES
                 $<$<CONFIG:Release>:${cereal_LIB_DIRS_RELEASE}>)
    set_property(TARGET cereal::cereal
                 APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS
                 $<$<CONFIG:Release>:${cereal_COMPILE_DEFINITIONS_RELEASE}>)
    set_property(TARGET cereal::cereal
                 APPEND PROPERTY INTERFACE_COMPILE_OPTIONS
                 $<$<CONFIG:Release>:${cereal_COMPILE_OPTIONS_RELEASE}>)

########## For the modules (FindXXX)
set(cereal_LIBRARIES_RELEASE cereal::cereal)
