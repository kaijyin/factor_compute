#include <iostream>
#include <vector>

#include <gtest/gtest.h>

using namespace std;
TEST(vector_ptr, test1) {
  vector<int> *v = new vector<int>(10, 1);
  vector<int> *v2 = new vector<int>(10, 2);
  vector<int> *v3 = new vector<int>(15, 3);

  cout << "v[0] = " << (*v)[0] << " " << v << " " << &((*v)[0]) << endl;
  *v = *v2;
  cout << "v[0] = " << (*v)[0] << " " << v << " " << &((*v)[0]) << endl;

  *v = *v3;
  cout << "v[0] = " << (*v)[0] << " " << v << " " << &((*v)[0]) << endl;
}

TEST(vector_resize, test1) {
  vector<int> nums = {1, 2, 3, 4, 5};
  nums.resize(10, 0);
  cout << "nums.size() = " << nums.size() << endl;
  for (size_t i = 0; i < nums.size(); ++i) {
    cout << "nums[" << i << "] = " << nums[i] << endl;
  }
}