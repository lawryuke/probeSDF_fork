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

//
// Created by Briac on 25/10/23.
//

#ifndef MYPROJECT_MLP_DEFINES_H
#define MYPROJECT_MLP_DEFINES_H

#define NEURONS 32 // Don't change
const int MAX_SMEM = 99*1024; // assuming compute capability 8.6 or 8.9
const int MLP_Input_size = 32;
const int MLP_Output_size = 3;

const int WEIGHTS_LAYER_A = NEURONS * MLP_Input_size;
const int WEIGHTS_LAYER_B = NEURONS * NEURONS;
const int WEIGHTS_LAYER_C = MLP_Output_size * NEURONS;

struct MLP_Data {
    float A[NEURONS][MLP_Input_size];
    float B[NEURONS][NEURONS];
    float C[MLP_Output_size][NEURONS];

    float dLoss_dA[NEURONS][MLP_Input_size];
    float dLoss_dB[NEURONS][NEURONS];
    float dLoss_dC[MLP_Output_size][NEURONS];

    uint16_t A16f[NEURONS][MLP_Input_size];
    uint16_t B16f[NEURONS][NEURONS];
    uint16_t C16f[MLP_Output_size][NEURONS];

    uint64_t adam_A[NEURONS][MLP_Input_size];
    uint64_t adam_B[NEURONS][ NEURONS];
    uint64_t adam_C[MLP_Output_size][NEURONS];
};


#endif //MYPROJECT_MLP_DEFINES_H
