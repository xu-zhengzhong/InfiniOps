# Probe the selected headers and libraries together. InfiniRT releases with
# and without the sparse factories can have the same package version.
include(CheckCXXSourceCompiles)

function(_infini_ops_check_sparse)
    set(CMAKE_REQUIRED_INCLUDES ${INFINI_RT_INCLUDE_DIRS})
    get_target_property(_imported infinirt IMPORTED)
    if(_imported)
        set(CMAKE_REQUIRED_LIBRARIES infinirt)
    else()
        # The in-tree runtime is not linked until the build step.
        set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    endif()

    if(WITH_METAX)
        set(_backend metax)
        list(APPEND CMAKE_REQUIRED_INCLUDES
            "${MACA_PATH}/include" "${MACA_PATH}/include/mcr" "${MACA_PATH}/include/mcsparse")
    else()
        set(_backend cambricon)
        list(APPEND CMAKE_REQUIRED_INCLUDES "${NEUWARE_HOME}/include")
    endif()

    unset(_infini_ops_sparse_runtime CACHE)
    check_cxx_source_compiles("
        #include <infini/rt.h>
        #include <infini/rt/${_backend}/runtime_.h>
        int main() {
            auto* volatile coo = &infini::rt::SparseTensorView::Coo;
            auto* volatile csr = &infini::rt::SparseTensorView::Csr;
            return !coo || !csr;
        }" _infini_ops_sparse_runtime)
    if(NOT _infini_ops_sparse_runtime)
        set(_sparse_missing "matching ${_backend} InfiniRT with `SparseTensorView`" PARENT_SCOPE)
        return()
    endif()

    if(WITH_METAX)
        # Reconfiguration may select a different SDK under MACA_PATH.
        unset(MACA_SPARSE_LIB CACHE)
        find_library(MACA_SPARSE_LIB NAMES mcsparse
            PATHS "${MACA_PATH}/lib" "${MACA_PATH}/lib64" NO_DEFAULT_PATH)
        if(EXISTS "${MACA_PATH}/include/mcsparse/mcsparse.h" AND EXISTS "${MACA_SPARSE_LIB}")
            set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
            set(CMAKE_REQUIRED_LIBRARIES "${MACA_SPARSE_LIB}" "${MACA_RUNTIME_LIB}")
            unset(_infini_ops_mcsparse CACHE)
            check_cxx_source_compiles("
                #include <mcsparse/mcsparse.h>
                int main() {
                    auto* volatile gather = &mcsparseGather;
                    auto* volatile scatter = &mcsparseScatter;
                    return !gather || !scatter;
                }" _infini_ops_mcsparse)
            if(_infini_ops_mcsparse)
                return()
            endif()
        endif()
        set(_sparse_missing "mcSPARSE headers and library with Gather and Scatter" PARENT_SCOPE)
    elseif(NOT CNCC_COMPILER OR NOT EXISTS "${CNCC_COMPILER}")
        set(_sparse_missing "Cambricon `cncc` compiler" PARENT_SCOPE)
    endif()
endfunction()

set(_sparse_generator_args "")
if(NOT INFINI_OPS_ENABLE_SPARSE STREQUAL "OFF")
    set(_sparse_missing "")
    if((NOT WITH_METAX AND NOT WITH_CAMBRICON) OR (WITH_METAX AND WITH_CAMBRICON))
        set(_sparse_missing "one matching MetaX or Cambricon backend")
    elseif(NOT GENERATE_OPERATOR_CALL_INSTANTIATIONS AND NOT GENERATE_PYTHON_BINDINGS)
        set(_sparse_missing "operator call instantiations or Python bindings")
    else()
        _infini_ops_check_sparse()
    endif()
    if(NOT _sparse_missing)
        set(_sparse_generator_args --enable-sparse)
    elseif(INFINI_OPS_ENABLE_SPARSE STREQUAL "ON")
        message(FATAL_ERROR "`INFINI_OPS_ENABLE_SPARSE=ON` requires ${_sparse_missing}.")
    else()
        message(STATUS "Sparse operators disabled (AUTO). Missing ${_sparse_missing}.")
    endif()
endif()
