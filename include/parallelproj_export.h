#pragma once

#if defined(PARALLELPROJ_STATIC)
// static library (only used for the PyPI wheels): no import/export decoration
#define PARALLELPROJ_API
#elif defined(_WIN32)
#if defined(PARALLELPROJ_EXPORTS)
#define PARALLELPROJ_API __declspec(dllexport)
#else
#define PARALLELPROJ_API __declspec(dllimport)
#endif
#else
#define PARALLELPROJ_API
#endif
