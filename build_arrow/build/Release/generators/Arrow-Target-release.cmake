# Avoid multiple calls to find_package to append duplicated properties to the targets
include_guard()########### VARIABLES #######################################################################
#############################################################################################
set(arrow_FRAMEWORKS_FOUND_RELEASE "") # Will be filled later
conan_find_apple_frameworks(arrow_FRAMEWORKS_FOUND_RELEASE "${arrow_FRAMEWORKS_RELEASE}" "${arrow_FRAMEWORK_DIRS_RELEASE}")

set(arrow_LIBRARIES_TARGETS "") # Will be filled later


######## Create an interface target to contain all the dependencies (frameworks, system and conan deps)
if(NOT TARGET arrow_DEPS_TARGET)
    add_library(arrow_DEPS_TARGET INTERFACE IMPORTED)
endif()

set_property(TARGET arrow_DEPS_TARGET
             APPEND PROPERTY INTERFACE_LINK_LIBRARIES
             $<$<CONFIG:Release>:${arrow_FRAMEWORKS_FOUND_RELEASE}>
             $<$<CONFIG:Release>:${arrow_SYSTEM_LIBS_RELEASE}>
             $<$<CONFIG:Release>:>)

####### Find the libraries declared in cpp_info.libs, create an IMPORTED target for each one and link the
####### arrow_DEPS_TARGET to all of them
conan_package_library_targets("${arrow_LIBS_RELEASE}"    # libraries
                              "${arrow_LIB_DIRS_RELEASE}" # package_libdir
                              "${arrow_BIN_DIRS_RELEASE}" # package_bindir
                              "${arrow_LIBRARY_TYPE_RELEASE}"
                              "${arrow_IS_HOST_WINDOWS_RELEASE}"
                              arrow_DEPS_TARGET
                              arrow_LIBRARIES_TARGETS  # out_libraries_targets
                              "_RELEASE"
                              "arrow"    # package_name
                              "${arrow_NO_SONAME_MODE_RELEASE}")  # soname

# FIXME: What is the result of this for multi-config? All configs adding themselves to path?
set(CMAKE_MODULE_PATH ${arrow_BUILD_DIRS_RELEASE} ${CMAKE_MODULE_PATH})

########## COMPONENTS TARGET PROPERTIES Release ########################################

    ########## COMPONENT Arrow::arrow_shared #############

        set(arrow_Arrow_arrow_shared_FRAMEWORKS_FOUND_RELEASE "")
        conan_find_apple_frameworks(arrow_Arrow_arrow_shared_FRAMEWORKS_FOUND_RELEASE "${arrow_Arrow_arrow_shared_FRAMEWORKS_RELEASE}" "${arrow_Arrow_arrow_shared_FRAMEWORK_DIRS_RELEASE}")

        set(arrow_Arrow_arrow_shared_LIBRARIES_TARGETS "")

        ######## Create an interface target to contain all the dependencies (frameworks, system and conan deps)
        if(NOT TARGET arrow_Arrow_arrow_shared_DEPS_TARGET)
            add_library(arrow_Arrow_arrow_shared_DEPS_TARGET INTERFACE IMPORTED)
        endif()

        set_property(TARGET arrow_Arrow_arrow_shared_DEPS_TARGET
                     APPEND PROPERTY INTERFACE_LINK_LIBRARIES
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_FRAMEWORKS_FOUND_RELEASE}>
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_SYSTEM_LIBS_RELEASE}>
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_DEPENDENCIES_RELEASE}>
                     )

        ####### Find the libraries declared in cpp_info.component["xxx"].libs,
        ####### create an IMPORTED target for each one and link the 'arrow_Arrow_arrow_shared_DEPS_TARGET' to all of them
        conan_package_library_targets("${arrow_Arrow_arrow_shared_LIBS_RELEASE}"
                              "${arrow_Arrow_arrow_shared_LIB_DIRS_RELEASE}"
                              "${arrow_Arrow_arrow_shared_BIN_DIRS_RELEASE}" # package_bindir
                              "${arrow_Arrow_arrow_shared_LIBRARY_TYPE_RELEASE}"
                              "${arrow_Arrow_arrow_shared_IS_HOST_WINDOWS_RELEASE}"
                              arrow_Arrow_arrow_shared_DEPS_TARGET
                              arrow_Arrow_arrow_shared_LIBRARIES_TARGETS
                              "_RELEASE"
                              "arrow_Arrow_arrow_shared"
                              "${arrow_Arrow_arrow_shared_NO_SONAME_MODE_RELEASE}")


        ########## TARGET PROPERTIES #####################################
        set_property(TARGET Arrow::arrow_shared
                     APPEND PROPERTY INTERFACE_LINK_LIBRARIES
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_OBJECTS_RELEASE}>
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_LIBRARIES_TARGETS}>
                     )

        if("${arrow_Arrow_arrow_shared_LIBS_RELEASE}" STREQUAL "")
            # If the component is not declaring any "cpp_info.components['foo'].libs" the system, frameworks etc are not
            # linked to the imported targets and we need to do it to the global target
            set_property(TARGET Arrow::arrow_shared
                         APPEND PROPERTY INTERFACE_LINK_LIBRARIES
                         arrow_Arrow_arrow_shared_DEPS_TARGET)
        endif()

        set_property(TARGET Arrow::arrow_shared APPEND PROPERTY INTERFACE_LINK_OPTIONS
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_LINKER_FLAGS_RELEASE}>)
        set_property(TARGET Arrow::arrow_shared APPEND PROPERTY INTERFACE_INCLUDE_DIRECTORIES
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_INCLUDE_DIRS_RELEASE}>)
        set_property(TARGET Arrow::arrow_shared APPEND PROPERTY INTERFACE_LINK_DIRECTORIES
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_LIB_DIRS_RELEASE}>)
        set_property(TARGET Arrow::arrow_shared APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_COMPILE_DEFINITIONS_RELEASE}>)
        set_property(TARGET Arrow::arrow_shared APPEND PROPERTY INTERFACE_COMPILE_OPTIONS
                     $<$<CONFIG:Release>:${arrow_Arrow_arrow_shared_COMPILE_OPTIONS_RELEASE}>)


    ########## AGGREGATED GLOBAL TARGET WITH THE COMPONENTS #####################
    set_property(TARGET arrow::arrow APPEND PROPERTY INTERFACE_LINK_LIBRARIES Arrow::arrow_shared)

########## For the modules (FindXXX)
set(arrow_LIBRARIES_RELEASE arrow::arrow)
