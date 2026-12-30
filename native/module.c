// SPDX-License-Identifier: Apache-2.0
#define Py_LIMITED_API 0x030B0000
#include <Python.h>
#include <string.h>
#include "omlx.h"

static int input_buffer(PyObject *object, Py_buffer *view, const char *format) {
    if (PyObject_GetBuffer(object, view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) {
        return -1;
    }
    if (strcmp(view->format, format) != 0 || view->itemsize != 4 ||
        (view->len && (uintptr_t)view->buf % 4)) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_TypeError, "expected an aligned native '%s' buffer", format);
        return -1;
    }
    return 0;
}

static int call_failed(void) {
    if (PyErr_Occurred()) {
        return 1;
    }
    if (blood_last_trap_code()) {
        PyErr_Format(PyExc_RuntimeError, "Blood: %s", blood_last_trap_msg());
        return 1;
    }
    return 0;
}

static PyObject *list_prefix_len(PyObject *self, PyObject *args) {
    PyObject *a, *b;
    if (!PyArg_ParseTuple(args, "O!O!:list_prefix_len", &PyList_Type, &a, &PyList_Type, &b)) {
        return NULL;
    }
    Py_ssize_t n = PyList_Size(a);
    Py_ssize_t m = PyList_Size(b);
    uint64_t length = omlx_list_prefix_len((const uint8_t *)a, (const uint8_t *)b,
                                           n < m ? n : m);
    return call_failed() ? NULL : PyLong_FromUnsignedLongLong(length);
}

static PyObject *packed_prefix_len(PyObject *self, PyObject *args) {
    PyObject *prompt, *stored;
    if (!PyArg_ParseTuple(args, "O!O:packed_prefix_len", &PyList_Type, &prompt, &stored)) {
        return NULL;
    }
    Py_buffer view;
    if (input_buffer(stored, &view, "i") < 0) {
        return NULL;
    }
    Py_ssize_t n = PyList_Size(prompt);
    Py_ssize_t count = view.len / view.itemsize;
    uint64_t length = omlx_prefix_len((const uint8_t *)prompt, count ? view.buf : NULL,
                                      n < count ? n : count);
    PyBuffer_Release(&view);
    return call_failed() ? NULL : PyLong_FromUnsignedLongLong(length);
}

static PyObject *pack(PyObject *tokens, size_t itemsize) {
    Py_ssize_t n = PyList_Size(tokens);
    if (n < 0) {
        return NULL;
    }
    if ((size_t)n > PY_SSIZE_T_MAX / itemsize) {
        return PyErr_NoMemory();
    }
    PyObject *result = PyBytes_FromStringAndSize(NULL, n * itemsize);
    if (!result) {
        return NULL;
    }
    char *data = PyBytes_AsString(result);
    bool ok = true;
    if (itemsize == sizeof(int32_t)) {
        ok = omlx_pack_history((const uint8_t *)tokens, (int32_t *)data, n);
    } else {
        omlx_pack_tokens((const uint8_t *)tokens, (int64_t *)data, n);
    }
    if (call_failed()) {
        Py_DECREF(result);
        return NULL;
    }
    if (!ok) {
        Py_DECREF(result);
        return PyErr_Format(PyExc_OverflowError, "token ID outside signed int32 range");
    }
    return result;
}

static PyObject *pack_tokens(PyObject *self, PyObject *tokens) {
    return pack(tokens, sizeof(int64_t));
}

static PyObject *pack_history(PyObject *self, PyObject *tokens) {
    return pack(tokens, sizeof(int32_t));
}

static PyObject *last_token_in(PyObject *self, PyObject *args) {
    PyObject *tokens, *candidates;
    if (!PyArg_ParseTuple(args, "O!O!:last_token_in", &PyList_Type, &tokens,
                          &PyList_Type, &candidates)) {
        return NULL;
    }
    Py_ssize_t n = PyList_Size(tokens);
    Py_ssize_t count = PyList_Size(candidates);
    if (!n || !count) {
        return PyLong_FromLong(0);
    }
    int64_t *ids = PyMem_Calloc(count, sizeof(*ids));
    if (!ids) {
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *item = PyList_GetItem(candidates, i);
        if (!item) {
            PyMem_Free(ids);
            return NULL;
        }
        long long value = PyLong_AsLongLong(item);
        if (value == -1 && PyErr_Occurred()) {
            PyMem_Free(ids);
            return NULL;
        }
        ids[i] = value;
    }
    uint64_t result = omlx_last_token_in((const uint8_t *)tokens, n, ids, count);
    PyMem_Free(ids);
    return call_failed() ? NULL : PyLong_FromUnsignedLongLong(result);
}

static PyObject *pcm16(PyObject *self, PyObject *samples) {
    Py_buffer view;
    if (input_buffer(samples, &view, "f") < 0) {
        return NULL;
    }
    Py_ssize_t n = view.len / view.itemsize;
    PyObject *result = PyBytes_FromStringAndSize(NULL, n * sizeof(int16_t));
    if (!result) {
        PyBuffer_Release(&view);
        return NULL;
    }
    omlx_pcm16(n ? view.buf : NULL, n, (int16_t *)PyBytes_AsString(result), n);
    PyBuffer_Release(&view);
    if (call_failed()) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}

static PyMethodDef methods[] = {
    {"list_prefix_len", list_prefix_len, METH_VARARGS, NULL},
    {"packed_prefix_len", packed_prefix_len, METH_VARARGS, NULL},
    {"pack_tokens", pack_tokens, METH_O, NULL},
    {"pack_history", pack_history, METH_O, NULL},
    {"last_token_in", last_token_in, METH_VARARGS, NULL},
    {"pcm16", pcm16, METH_O, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_blood", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__blood(void) {
    return PyModule_Create(&module);
}
