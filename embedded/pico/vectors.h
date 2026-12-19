// Fixed test inputs (first CTRL_NIN columns are used). Same on host and on the Pico.
#define NVEC 6
static const int8_t TEST_IN[NVEC][4] = {
  {0,0,0,0},{10,-5,20,-7},{-40,30,-15,60},{100,-100,50,-50},{-127,127,-127,127},{63,12,-90,5}
};
