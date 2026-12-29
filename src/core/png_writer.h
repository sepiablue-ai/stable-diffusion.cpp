#ifndef __SD_CORE_PNG_WRITER_H__
#define __SD_CORE_PNG_WRITER_H__

#include <cstdint>
#include <vector>

// An 8-bit picture (1 to 4 channels, rows without gaps) as a PNG file. Strips of rows are filtered and compressed on
// several threads; every strip becomes an IDAT chunk of its own.
std::vector<uint8_t> sd_encode_png(const uint8_t* pixels, int width, int height, int channels, int threads = 0);

#endif  // __SD_CORE_PNG_WRITER_H__
