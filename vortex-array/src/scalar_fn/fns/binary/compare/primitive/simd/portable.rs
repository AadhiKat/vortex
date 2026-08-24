// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use super::SimdCompare;
use crate::dtype::NativePType;

impl<T: NativePType> SimdCompare for T {}
