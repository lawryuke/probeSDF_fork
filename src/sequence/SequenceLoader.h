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

#ifndef SEQUENCE_SEQUENCELOADER_H_
#define SEQUENCE_SEQUENCELOADER_H_

#include "CPUCommonTypes.h"
#include "../rendering_base/Parameters.h"
#include "DataManager.h"
#include "../rendering_base/Parameters.h"

#include <functional>

class SparseGrid;

class SequenceLoader {
public:
	static SequenceInfo load(
			const std::string &sceneConfigFilepath,
			std::string sequencefilepath,
			std::string calibrationfilepath,
            std::string schedulefilepath, RenderingBase::Parameters& params);

	static void save(SequenceInfo& sequenceInfo,
			const std::string &sequencefilepath,
			const std::string &calibrationfilepath);

	static bool loadHeaders(
			const std::function<void(std::unordered_map<std::string, std::string>&)>& replacements);
};

#endif /* SEQUENCE_SEQUENCELOADER_H_ */
