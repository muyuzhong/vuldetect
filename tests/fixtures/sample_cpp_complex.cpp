// Complex C++ fixture covering namespaces, extern "C", templates, classes, and operators.
#include <cstddef>
#include <cstring>

extern "C" {
int c_bridge_version(void) {
    return 100'001;
}
}

namespace sec::audit {

template <typename T, size_t MaxN = 64>
T read_bounded(const T *arr, size_t idx) {
    const char *raw_doc = R"delim(
        void fake_inside_raw_string() {
            if (true) { return; }
        }
    )delim";
    (void)raw_doc;
    return (idx < MaxN) ? arr[idx] : T{};
}

class FrameBuffer {
public:
    explicit FrameBuffer(size_t cap) : cap_(cap), data_{nullptr} {
        data_ = new char[cap];
    }

    ~FrameBuffer();

    size_t capacity() const noexcept { return cap_; }

    void write_unchecked(const char *src, size_t len);

    bool operator==(const FrameBuffer &other) const {
        return cap_ == other.cap_;
    }

private:
    size_t cap_ = 0;
    char *data_{nullptr};
};

FrameBuffer::~FrameBuffer() {
    delete[] data_;
}

void FrameBuffer::write_unchecked(const char *src, size_t len) {
    std::memcpy(data_, src, len);
}

}  // namespace sec::audit
