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

#include "FileButton.h"

bool FileButton::filesDropped = false;
std::vector<std::string> FileButton::droppedFiles;
std::unordered_map<std::string, FileButton::DialogAction> FileButton::registeredDialogs;

