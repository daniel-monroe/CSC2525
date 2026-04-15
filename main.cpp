// SmallSets.cpp : This file contains the 'main' function. Program execution begins and ends there.
// https://arxiv.org/pdf/1911.13014

#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <cmath>
#include <exception>
#include <type_traits>
#include <memory>
#include <assert.h>
#include <chrono>
#include <random>
#include <algorithm>
#include <iomanip>
#include <intrin.h>



using namespace std;

inline size_t popcount64(uint64_t x) {
  return static_cast<size_t>(__popcnt64(x));
}

class Bitmap {
private:
  std::vector<uint64_t> data;
  size_t bit_count = 0;

public:
  Bitmap() {
    data.push_back(0); // Start with one empty word
  }


  // Unary encoding: write q ones followed by a zero
  void writeUnary(uint64_t q) {
    for (uint64_t i = 0; i < q; ++i) {
      append(1, 1);
    }
    append(0, 1);
  }


  void append(uint64_t value, uint64_t n) {
    if (n == 0) return;

    // Ensure we only take the n bits we care about from value
    if (n < 64) {
      value &= (1ull << n) - 1;
    }

    for (int i = n - 1; i >= 0; --i) {
      uint64_t bit = (value >> i) & 1;

      size_t word_idx = bit_count / 64;
      size_t bit_offset = bit_count % 64;

      if (word_idx >= data.size()) {
        data.push_back(0);
      }

      if (bit) {
        // Store bits from most to least significant bit
        data[word_idx] |= (1ull << (63 - bit_offset));
      }
      bit_count++;
    }
  }

  bool get(size_t index) const {
    if (index >= bit_count) {
      throw std::out_of_range("Index out of bounds");
    }
    size_t word_idx = index / 64;
    size_t offset = index % 64;
    return (data[word_idx] >> (63 - offset)) & 1;
  }

  uint64_t readBits(size_t& pos, uint64_t n) const {
      if (n == 0) return 0;
      size_t word_idx  = pos / 64;
      size_t bit_offset = pos % 64;
      pos += n;

      if (bit_offset + n <= 64) {
          // All bits in one word
          uint64_t shift = 64 - bit_offset - n;
          uint64_t mask  = (n == 64) ? ~0ull : (1ull << n) - 1;
          return (data[word_idx] >> shift) & mask;
      } else {
          // Spans two words
          uint64_t bits_first  = 64 - bit_offset;
          uint64_t bits_second = n - bits_first;
          uint64_t hi = data[word_idx]     & ((1ull << bits_first)  - 1);
          uint64_t lo = data[word_idx + 1] >> (64 - bits_second);
          return (hi << bits_second) | lo;
      }
  }

  uint64_t size() const {
    return bit_count;
  }

  // Raw access to the underlying 64-bit words
  const std::vector<uint64_t>& get_data() const {
    return data;
  }

  void clear() {
    data.assign(1, 0);
    bit_count = 0;
  }
};


class EliasFano {
private:
  Bitmap low_bits;
  Bitmap high_bits;
  uint64_t n;
  uint64_t l;
  uint64_t total_zeros;

  std::vector<uint64_t> inventory; // For finding offsets for values
  const uint64_t sampling_rate = 64;

public:
  EliasFano(const std::vector<uint64_t>& x) {
    if (x.empty()) return;
    n = x.size();
    uint64_t u = x.back();

    l = (u > n) ? static_cast<uint64_t>(std::log2(static_cast<double>(u) / n)) : 0;
    total_zeros = u >> l;

    uint64_t last_high = 0;
    uint64_t zeros_count = 0;

    for (size_t i = 0; i < n; ++i) {

      // low bits
      uint64_t low = x[i] & ((1ull << l) - 1);
      low_bits.append(low, l);

      // high bits
      uint64_t cur_high = x[i] >> l;
      for (uint64_t j = 0; j < (cur_high - last_high); ++j) {
        if (zeros_count % sampling_rate == 0) {
          inventory.push_back(high_bits.size());
        }
        high_bits.append(0, 1);
        zeros_count++;
      }
      high_bits.append(1, 1);
      last_high = cur_high;
    }
  }

  bool contains(uint64_t target) const {
    if (n == 0) return false;
    uint64_t target_h = target >> l;
    if (target_h > total_zeros) return false;
    uint64_t target_l = target & ((1ull << l) - 1);

    size_t bit_pos;
    size_t current_rank;

    if (target_h == 0) {
      bit_pos = 0;
      current_rank = 0;
    }
    else {
      bit_pos = select0(target_h);
      bit_pos++;
      current_rank = bit_pos - target_h;
    }

    while (bit_pos < high_bits.size() && high_bits.get(bit_pos)) {
      size_t low_pos = current_rank * l;
      uint64_t stored_l = low_bits.readBits(low_pos, l);

      if (stored_l == target_l) return true;
      if (stored_l > target_l) return false; // Sorted, early exit!

      bit_pos++;
      current_rank++;
    }

    return false;
  }

  uint64_t size() const {
    return (low_bits.size() + high_bits.size()) / 8 + sizeof(*this);
  }

private:
  size_t select0(size_t k) const {
    size_t inventory_idx = (k - 1) / sampling_rate;
    size_t bit_pos = inventory[inventory_idx];
    size_t count = inventory_idx * sampling_rate + 1;

    if (count == k) return bit_pos;
    bit_pos++; // the inventory position itself is a zero, already counted

    const auto& raw = high_bits.get_data();

    while (true) {
      size_t word_idx = bit_pos / 64;
      size_t bit_offset = bit_pos % 64;

      // Shift the word so our starting bit is at the MSB
      uint64_t word = raw[word_idx] << bit_offset;
      size_t   valid_bits = 64 - bit_offset;
      size_t   zeros_here = valid_bits - popcount64(word);

      if (count + zeros_here >= k) {
        // Target zero is in this word — scan only within it
        for (size_t i = 0; i < valid_bits; ++i) {
          if (!(word & (1ull << 63))) {
            if (++count == k) return bit_pos;
          }
          word <<= 1;
          ++bit_pos;
        }
      }

      count += zeros_here;
      bit_pos = (word_idx + 1) * 64;
    }
  }
};
class GolombCoding {
public:
  Bitmap bitmap;
  uint64_t log2m;
  uint64_t n;

  GolombCoding(const std::vector<uint64_t>& x) {
    if (x.empty()) return;

    n = x.size();
    uint64_t u = x.back() - x.front();
    log2m = (u > n) ? static_cast<uint64_t>(std::log2((double)u / n)) : 0;
    uint64_t m = 1ull << log2m;

    uint64_t lastnum = 0;
    for (uint64_t num : x) {
      uint64_t diff = num - lastnum;

      // Write quotient in unary
      uint64_t q = diff >> log2m;
      for (uint64_t i = 0; i < q; ++i) bitmap.append(1, 1);
      bitmap.append(0, 1);

      // Write remainder in binary
      uint64_t r = diff & (m - 1);
      bitmap.append(r, log2m);

      lastnum = num;
    }
  }

  bool contains(uint64_t target) const {
    if (n == 0) return false;

    size_t bit_pos = 0;
    uint64_t current_val = 0;

    for (size_t i = 0; i < n; ++i) {
      // Decode quotient
      uint64_t q = 0;
      while (bit_pos < bitmap.size() && bitmap.get(bit_pos)) {
        q++;
        bit_pos++;
      }
      bit_pos++; 

      // Decode remainder
      uint64_t r = bitmap.readBits(bit_pos, log2m);

      // Reconstruct number
      current_val += (q << log2m) | r;

      if (current_val == target) return true;
      if (current_val > target) return false;
    }
    return false;
  }

  uint64_t size() const {
    return bitmap.size() / 8 + sizeof(*this);
  }

};


template <typename T>
std::vector<T> load_sosd_dataset(const std::string& filepath) {
  // Open the file in binary mode
  std::ifstream file(filepath, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open file: " + filepath);
  }

  // 1. Read the 64-bit length header
  uint64_t num_items;
  if (!file.read(reinterpret_cast<char*>(&num_items), sizeof(uint64_t))) {
    throw std::runtime_error("Failed to read the header size.");
  }

  // 2. Allocate the vector and read the remaining data payload
  std::vector<T> data(num_items);
  if (!file.read(reinterpret_cast<char*>(data.data()), num_items * sizeof(T))) {
    throw std::runtime_error("Failed to read the complete dataset.");
  }

  return data;
}


template <typename T>
class BucketedCoding {
private:
  uint64_t p;           // Prefix length in bits
  uint64_t num_buckets; // 2^p
  uint64_t min_val;     // Rename to avoid conflict with std::min
  uint64_t log2u;       // Effective bit-width of the range
  uint64_t shift;       // The calculated shift to extract the prefix
  uint64_t mask;
  std::vector<std::unique_ptr<T>> buckets;

public:
  BucketedCoding(const std::vector<uint64_t>& data, uint32_t prefix_len)
    : p(prefix_len), num_buckets(1ULL << prefix_len) {

    buckets.resize(num_buckets);
    if (data.empty()) return;

    min_val = data[0];
    uint64_t range = data.back() - min_val;

    // log2u: number of bits we actually need
    log2u = (range == 0) ? 1 : static_cast<uint64_t>(std::ceil(std::log2(static_cast<double>(range + 1))));
    mask = (1ull << log2u) - 1;

    if (log2u > p) {
      shift = log2u - p;
    }
    else {
      shift = 0;
    }

    size_t start_idx = 0;
    for (uint64_t i = 0; i < num_buckets; ++i) {
      size_t end_idx = start_idx;

      // Which elements belong to this bucket?
      while (end_idx < data.size()) {
        uint64_t rel_val = data[end_idx] - min_val;
        if ((rel_val >> shift) != i) break;
        end_idx++;
      }

      if (end_idx > start_idx) {
        std::vector<uint64_t> bucket_data;
        bucket_data.reserve(end_idx - start_idx);

        for (size_t k = start_idx; k < end_idx; ++k) {
          bucket_data.push_back(data[k] - min_val);
        }

        buckets[i] = std::make_unique<T>(bucket_data);
      }
      start_idx = end_idx;
    }
  }

  bool contains(uint64_t target) const {
    if (target < min_val) return false;

    target -= min_val;

    if (log2u < 64 && target >= (1ULL << log2u)) return false;

    uint64_t bucket_idx = target >> shift;

    if (bucket_idx >= num_buckets || !buckets[bucket_idx]) {
      return false;
    }

    return buckets[bucket_idx]->contains(target & mask);
  }

  uint64_t size() const {
    uint64_t total_size = sizeof(*this);
    total_size += buckets.size() * sizeof(std::unique_ptr<T>);
    for (const auto& bucket : buckets) {
      if (bucket) {
        total_size += bucket->size();
      }
    }
    return total_size;
  }
};

template <typename T>
void run_benchmark(const T& encoder, const std::vector<uint64_t>& original_data, size_t num_queries = 1000000) {
  std::cout << "\n--- Starting Benchmark (" << num_queries << " queries) ---" << std::endl;

  // Prepare positive queries
  std::mt19937 gen(42); // Fixed seed for reproducibility
  std::uniform_int_distribution<size_t> dist(0, original_data.size() - 1);

  std::vector<uint64_t> positive_queries(num_queries);
  for (size_t i = 0; i < num_queries; ++i) {
    positive_queries[i] = original_data[dist(gen)];
  }

  // Prepare probably negative queries
  std::vector<uint64_t> negative_queries(num_queries);
  for (size_t i = 0; i < num_queries; ++i) {
    negative_queries[i] = original_data[dist(gen)] + 1;
  }

  // Benchmark Positive Lookups
  auto start = std::chrono::high_resolution_clock::now();
  size_t hits = 0;
  for (uint64_t val : positive_queries) {
    if (encoder.contains(val)) hits++;
  }
  auto end = std::chrono::high_resolution_clock::now();

  auto pos_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  // Benchmark negative Lookups
  start = std::chrono::high_resolution_clock::now();
  size_t misses = 0;
  for (uint64_t val : negative_queries) {
    if (!encoder.contains(val)) misses++;
  }
  end = std::chrono::high_resolution_clock::now();

  auto neg_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  // Results
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "Positive Lookups: " << (double)pos_duration / num_queries << " ns/op (" << hits << " hits)" << std::endl;
  std::cout << "Negative Lookups: " << (double)neg_duration / num_queries << " ns/op (" << misses << " misses)" << std::endl;

  double size_mb = encoder.size() / (1024.0 * 1024.0);
  std::cout << "Structure Size:   " << size_mb << " MB" << std::endl;
  std::cout << "Bits per element: " << (double)(encoder.size() * 8) / original_data.size() << " bits" << std::endl;
}

int main() {
  using DataType = uint64_t;
  using EncodingType = BucketedCoding<EliasFano>;

  std::string dataset_path = "C:/Users/micro/Downloads/wiki_ts_200M_uint64/wiki_ts_200M_uint64";
  auto data = load_sosd_dataset<DataType>(dataset_path);
  std::cout << "Constructing Encoder..." << std::endl;
  EncodingType encoder(data, 5);
  run_benchmark(encoder, data, 1000);

  return 0;
}
