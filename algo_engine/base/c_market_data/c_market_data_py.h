#ifndef C_MARKET_DATA_PY_H
#define C_MARKET_DATA_PY_H

#include <Python.h>

#include <cbase/allocator_protocol/c_dual_interface.h>
#include <cbase/backports/pylong.h>

#include <algo_engine/base/c_market_data/c_market_data.h>

typedef struct md_variant_pyclass {
    // === PyObject_HEAD ====
    PyObject_HEAD  // macro already ends with ';' since Python 3.11 - a trailing ';' makes an empty declaration, which MSVC's C frontend rejects (C2059)
        // === Pyx Virt Table ===
    void*         __pyx_vtab;
    // === PyObject __dict__ ===
    PyObject*         py_dict;
    // === Readonly header address ===
    uintptr_t         data_addr;
    // === bint ownership marker ===
    int               owner;
    md_variant const* header;
} md_variant_pyclass;

typedef struct md_trade_report_pyclass {
    md_variant_pyclass base;
    ccp_ctx            ccp_ctx;
} md_trade_report_pyclass;

typedef struct md_trade_instruction_pyclass {
    md_variant_pyclass base;
    ccp_ctx            ccp_ctx;
} md_trade_instruction_pyclass;

// ========== Python Object ID Conversion ==========

/**
 * @brief The uuid.UUID type, imported once per translation unit.
 * @return The type object (borrowed from the cache), or NULL with an error set.
 */
static inline PyObject* c_md_uuid_type(void);

/**
 * @brief Set an id buffer from a Python object value.
 *
 * Accepts None, int (uint64/int64/uint128/int128 by range), str, bytes and
 * uuid.UUID. A value that does not fit `capacity` sets ValueError; an
 * unsupported type sets TypeError. The id buffer is left zeroed by the caller.
 *
 * @param id_type Output id discriminator.
 * @param data Output id bytes (capacity + 1 bytes, the last one stays NUL).
 * @param capacity Maximum id length in bytes.
 * @param id_value Python value to encode.
 * @return 0 on success, -1 with a Python error set on failure.
 */
static inline int       c_md_set_id_value(md_id_type* id_type, char* data, size_t capacity, PyObject* id_value);

/**
 * @brief Decode an id buffer into a new Python object.
 * @param id_type Id discriminator.
 * @param data Id bytes.
 * @param capacity Capacity the buffer was written with.
 * @return A new reference, or NULL with a Python error set on failure.
 */
static inline PyObject* c_md_get_id_value(md_id_type id_type, const char* data, size_t capacity);

/**
 * @brief Set an md_id buffer from a Python object value.
 * @param id_ptr Destination id.
 * @param id_value Python value: None, int, str, bytes or uuid.UUID.
 */
static inline void      c_set_id(md_id* id_ptr, PyObject* id_value);

/**
 * @brief Decode an md_id buffer into a new Python object.
 * @param id_ptr Source id.
 * @return A new reference (None for an unset id), or NULL with an error set.
 */
static inline PyObject* c_get_id(const md_id* id_ptr);

/**
 * @brief Set a long_md_id buffer from a Python object value.
 * @param id_ptr Destination id.
 * @param id_value Python value: None, int, str, bytes or uuid.UUID.
 */
static inline void      c_set_long_id(long_md_id* id_ptr, PyObject* id_value);

/**
 * @brief Decode a long_md_id buffer into a new Python object.
 * @param id_ptr Source id.
 * @return A new reference (None for an unset id), or NULL with an error set.
 */
static inline PyObject* c_get_long_id(const long_md_id* id_ptr);

// ========== Python Object ID Conversion (implementation) ==========

static inline PyObject* c_md_uuid_type(void) {
    static PyObject* uuid_type = NULL;

    if (uuid_type) return uuid_type;

    PyObject* module = PyImport_ImportModule("uuid");
    if (!module) return NULL;
    uuid_type = PyObject_GetAttrString(module, "UUID");
    Py_DECREF(module);
    return uuid_type;
}

/**
 * @brief Encode a Python int into an id buffer by range.
 *
 * uint64 when the value is below UINT64_MAX, int64 above INT64_MIN, then the
 * 128-bit widths, all subject to the MID_ALLOW_* capacity flags. A value
 * outside the widest allowed range sets ValueError.
 */
static inline int c_md_set_int_id(md_id_type* id_type, char* data, PyObject* id_value) {
    int       overflow = 0;
    long long i64      = PyLong_AsLongLongAndOverflow(id_value, &overflow);

    if (overflow == 0) {
        if (i64 >= 0) {
            if (MID_ALLOW_INT64) {
                // A non-negative int64 is below UINT64_MAX, so it is a uint64.
                *id_type       = MID_UINT64;
                uint64_t value = (uint64_t) i64;
                memcpy(data, &value, sizeof(value));
                return 0;
            }
            if (MID_ALLOW_INT128) {
                uint128_t value;
                memset(&value, 0, sizeof(value));
                if (PyLong_AsUInt128(id_value, &value) < 0) goto too_large;  // unreachable: the value fits int64
                *id_type = MID_UINT128;
                c_write_uint128(data, value);
                return 0;
            }
            PyErr_Format(PyExc_ValueError, "Integer ID %R is too large to fit in the ID buffer.", id_value);
            return -1;
        }

        if (MID_ALLOW_INT64 && i64 != INT64_MIN) {
            *id_type      = MID_INT64;
            int64_t value = (int64_t) i64;
            memcpy(data, &value, sizeof(value));
            return 0;
        }
        if (MID_ALLOW_INT128) {
            int128_t value;
            memset(&value, 0, sizeof(value));
            if (PyLong_AsInt128(id_value, &value) < 0) goto too_small;
            *id_type = MID_INT128;
            c_write_int128(data, value);
            return 0;
        }
        PyErr_Format(PyExc_ValueError, "Integer ID %R is too small to fit in the ID buffer.", id_value);
        return -1;
    }

    if (overflow > 0) {
        // A positive value above INT64_MAX: uint64 first, then uint128.
        unsigned long long u64 = PyLong_AsUnsignedLongLong(id_value);
        if (u64 != (unsigned long long) -1 || !PyErr_Occurred()) {
            if (MID_ALLOW_INT64 && u64 < UINT64_MAX) {
                *id_type       = MID_UINT64;
                uint64_t value = (uint64_t) u64;
                memcpy(data, &value, sizeof(value));
                return 0;
            }
            if (MID_ALLOW_INT128) {
                uint128_t value;
                memset(&value, 0, sizeof(value));
                if (PyLong_AsUInt128(id_value, &value) < 0) goto too_large;
                *id_type = MID_UINT128;
                c_write_uint128(data, value);
                return 0;
            }
            goto too_large;
        }
        PyErr_Clear();

        if (MID_ALLOW_INT128) {
            uint128_t  value;
            Py_ssize_t needed;
            memset(&value, 0, sizeof(value));
            needed = PyLong_AsUInt128(id_value, &value);
            if (needed >= 0 && needed <= (Py_ssize_t) sizeof(value) && c_u128_cmp(value, UINT128_MAX) < 0) {
                *id_type = MID_UINT128;
                c_write_uint128(data, value);
                return 0;
            }
            if (PyErr_Occurred()) PyErr_Clear();
        }
        goto too_large;
    }

    // overflow < 0: the value is below INT64_MIN, int128 is the only fit.
    if (MID_ALLOW_INT128) {
        int128_t   value;
        Py_ssize_t needed;
        memset(&value, 0, sizeof(value));
        needed = PyLong_AsInt128(id_value, &value);
        if (needed >= 0 && needed <= (Py_ssize_t) sizeof(value) && c_i128_cmp(value, INT128_MIN) > 0) {
            *id_type = MID_INT128;
            c_write_int128(data, value);
            return 0;
        }
        if (PyErr_Occurred()) PyErr_Clear();
    }

too_small:
    PyErr_Format(PyExc_ValueError, "Integer ID %R is too small to fit in the ID buffer.", id_value);
    return -1;

too_large:
    PyErr_Format(PyExc_ValueError, "Integer ID %R is too large to fit in the ID buffer.", id_value);
    return -1;
}

static inline int c_md_set_id_value(md_id_type* id_type, char* data, size_t capacity, PyObject* id_value) {
    if (!id_value || id_value == Py_None) {
        *id_type = MID_UNKNOWN;
        return 0;
    }

    if (PyLong_Check(id_value)) {
        return c_md_set_int_id(id_type, data, id_value);
    }

    if (PyUnicode_Check(id_value)) {
        Py_ssize_t  length = 0;
        const char* chars  = PyUnicode_AsUTF8AndSize(id_value, &length);
        if (!chars) return -1;
        if ((size_t) length > capacity) {
            PyErr_Format(PyExc_ValueError, "String ID %R is too long to fit in the ID buffer.", id_value);
            return -1;
        }
        *id_type = MID_STRING;
        memcpy(data, chars, (size_t) length);
        return 0;
    }

    if (PyBytes_Check(id_value)) {
        char*      chars  = NULL;
        Py_ssize_t length = 0;
        if (PyBytes_AsStringAndSize(id_value, &chars, &length) < 0) return -1;
        if ((size_t) length > capacity) {
            PyErr_Format(PyExc_ValueError, "Byte ID %R is too long to fit in the ID buffer.", id_value);
            return -1;
        }
        *id_type = MID_BYTE;
        memcpy(data, chars, (size_t) length);
        return 0;
    }

    PyObject* uuid_type = c_md_uuid_type();
    if (!uuid_type) return -1;

    int is_uuid = PyObject_IsInstance(id_value, uuid_type);
    if (is_uuid < 0) return -1;
    if (is_uuid) {
        PyObject*  bytes_le = PyObject_GetAttrString(id_value, "bytes_le");
        char*      chars    = NULL;
        Py_ssize_t length   = 0;
        if (!bytes_le) return -1;
        *id_type = MID_UUID;
        if (PyBytes_AsStringAndSize(bytes_le, &chars, &length) < 0) {
            Py_DECREF(bytes_le);
            return -1;
        }
        if (length != 16 || !MID_ALLOW_INT128) {
            Py_DECREF(bytes_le);
            PyErr_Format(PyExc_ValueError, "UUID ID %R does not fit in the ID buffer.", id_value);
            return -1;
        }
        memcpy(data, chars, 16);
        Py_DECREF(bytes_le);
        return 0;
    }

    PyErr_Format(PyExc_TypeError, "Unsupported id type %.200s.", Py_TYPE(id_value)->tp_name);
    return -1;
}

static inline PyObject* c_md_get_id_value(md_id_type id_type, const char* data, size_t capacity) {
    switch (id_type) {
        case MID_UNKNOWN:
            Py_RETURN_NONE;
        case MID_UINT64: {
            uint64_t value;
            memcpy(&value, data, sizeof(value));
            return PyLong_FromUnsignedLongLong(value);
        }
        case MID_INT64: {
            int64_t value;
            memcpy(&value, data, sizeof(value));
            return PyLong_FromLongLong(value);
        }
        case MID_UINT128:
            return PyLong_FromUInt128(c_read_uint128(data));
        case MID_INT128:
            return PyLong_FromInt128(c_read_int128(data));
        case MID_STRING:
            return PyUnicode_FromString(data);
        case MID_BYTE: {
            size_t length = capacity;
            while (length > 0 && data[length - 1] == '\0') length--;
            return PyBytes_FromStringAndSize(data, (Py_ssize_t) length);
        }
        case MID_UUID: {
            PyObject* uuid_type = c_md_uuid_type();
            PyObject* bytes_le;
            PyObject* args;
            PyObject* kwargs;
            PyObject* result = NULL;
            if (!uuid_type) return NULL;
            bytes_le = PyBytes_FromStringAndSize(data, 16);
            if (!bytes_le) return NULL;
            args = PyTuple_New(0);
            if (!args) {
                Py_DECREF(bytes_le);
                return NULL;
            }
            kwargs = PyDict_New();
            if (!kwargs) {
                Py_DECREF(args);
                Py_DECREF(bytes_le);
                return NULL;
            }
            if (PyDict_SetItemString(kwargs, "bytes_le", bytes_le) == 0) {
                result = PyObject_Call(uuid_type, args, kwargs);
            }
            Py_DECREF(kwargs);
            Py_DECREF(args);
            Py_DECREF(bytes_le);
            return result;
        }
        default:
            PyErr_Format(PyExc_ValueError, "Cannot decode the id buffer with type %d.", (int) id_type);
            return NULL;
    }
}

static inline void c_set_id(md_id* id_ptr, PyObject* id_value) {
    if (!id_ptr) return;
    memset(id_ptr, 0, sizeof(md_id));
    c_md_set_id_value(&id_ptr->id_type, id_ptr->data, ID_SIZE, id_value);
}

static inline PyObject* c_get_id(const md_id* id_ptr) {
    if (!id_ptr) return NULL;
    return c_md_get_id_value(id_ptr->id_type, id_ptr->data, ID_SIZE);
}

static inline void c_set_long_id(long_md_id* id_ptr, PyObject* id_value) {
    if (!id_ptr) return;
    memset(id_ptr, 0, sizeof(long_md_id));
    c_md_set_id_value(&id_ptr->id_type, id_ptr->data, LONG_ID_SIZE, id_value);
}

static inline PyObject* c_get_long_id(const long_md_id* id_ptr) {
    if (!id_ptr) return NULL;
    return c_md_get_id_value(id_ptr->id_type, id_ptr->data, LONG_ID_SIZE);
}

#endif  // C_MARKET_DATA_PY_H
