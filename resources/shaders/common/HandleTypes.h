//
// Copyright (C) 2024, Inria
// MORPHEO research group, https://team.inria.fr/morpheo
// All rights reserved.
//
// This software is free for non-commercial, research and evaluation use
// under the terms of the LICENSE.md file.
//
// For inquiries contact briac.toussaint@inria.fr, jean-sebastien.franco@inria.fr
//

/*
 * HandleTypes.h
 *
 *  Created on: 13 mars 2023
 *      Author: Briac
 */

#ifndef COMMON_HANDLETYPES_H_
#define COMMON_HANDLETYPES_H_

#ifdef __cplusplus
#include <cstdint>
#endif

struct texture_handle{
	uint64_t tex;
	uint64_t img;
};

struct buffer_handle{
	uint64_t ptr;
	int64_t size;
};



#endif /* COMMON_HANDLETYPES_H_ */
