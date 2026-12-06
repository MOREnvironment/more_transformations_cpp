// Version of the library. Major and minor equal those of the Python library whose public API it mirrors; the patch
// number counts releases of the C++ package alone (1.0.1: the pkg-config file). 1.1.0 mirrors Python 1.1.1: the
// Python 1.1.0 kernels have no C++ counterpart by design, so the first Python release that C++ mirrors on the 1.1 line
// is 1.1.1 (angles.unwrap_sequence, the roll range of roll_pitch_from_acc). 1.1.1 mirrors Python 1.1.2 (ssa and
// wrap_0_2pi reduce by the true 2 pi). The CI test vectors are generated from the
// Python release whose public API the C++ release mirrors, named in the CHANGELOG, not from major.minor.0.
#pragma once

#define MORE_TRANSFORMATIONS_VERSION_MAJOR 1
#define MORE_TRANSFORMATIONS_VERSION_MINOR 1
#define MORE_TRANSFORMATIONS_VERSION_PATCH 1
#define MORE_TRANSFORMATIONS_VERSION "1.1.1"
