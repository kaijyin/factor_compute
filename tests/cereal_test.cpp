#include <assert.h>
#include <cereal/archives/binary.hpp>
#include <cereal/types/memory.hpp>
#include <cereal/types/unordered_map.hpp>
#include <fstream>
#include <gtest/gtest.h>
struct MyRecord {
  uint8_t x, y;
  float z;

  template <class Archive>
  void serialize(Archive &ar)
  {
    ar(x, y, z);
  }
};

struct SomeData {
  int32_t id;
  std::shared_ptr<std::unordered_map<uint32_t, MyRecord>> data;

  template <class Archive>
  void save(Archive &ar) const
  {
    ar(id, data);
  }

  template <class Archive>
  void load(Archive &ar)
  {
    ar(id, data);
  }
};

TEST(CerealTest, BinaryArchive)
{
  {
    std::ofstream os("out.cereal", std::ios::binary);
    cereal::BinaryOutputArchive archive(os);

    SomeData myData;
    myData.id = 1;
    myData.data = std::make_shared<std::unordered_map<uint32_t, MyRecord>>();
    (*myData.data)[1] = {1, 2, 3.0f};
    (*myData.data)[2] = {4, 5, 6.0f};
    archive(myData);
  }
  {
    std::ifstream is("out.cereal", std::ios::binary);
    cereal::BinaryInputArchive archive(is);
    SomeData myData;
    archive(myData);
    assert(myData.id == 1);
    assert(myData.data->size() == 2);
    assert((*myData.data)[1].x == 1);
    assert((*myData.data)[1].y == 2);
    assert((*myData.data)[1].z == 3.0f);
    assert((*myData.data)[2].x == 4);
    assert((*myData.data)[2].y == 5);
    assert((*myData.data)[2].z == 6.0f);
  }
}
