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

#ifndef SEQUENCE_FILEBUTTON_H_
#define SEQUENCE_FILEBUTTON_H_

#include <string>
#include <vector>
#include "../IconFontCppHeaders/IconsFontAwesome5.h"

#include "../imgui/imgui.h"
#include "../imgui/imgui_impl_glfw.h"
#include "../imgui/imgui_impl_opengl3.h"
#include "../ImGuiFileDialog/ImGuiFileDialog.h"

#include "../rendering_base/Parameters.h"

struct GLFWwindow;

class FileButton{
public:
	static void drop_callback(GLFWwindow* window, int count, const char** paths) {
		droppedFiles.clear();
		for (int i = 0;  i < count;  i++){
			droppedFiles.push_back(paths[i]);
		}
		if(count > 0){
			filesDropped = true;
		}
	}

	static bool fileButton(RenderingBase::Parameters& params,
				const std::string& buttonName,
				const std::string& keyName,
				const char* types,
				const std::string& paramName,
				const std::string& defaultSearchPath=""){

		std::function<void(std::string, std::string, std::string)> no_action =
				[](std::string paramsKey, std::string path, std::string filePath){};

		return fileButton(params, buttonName, keyName, types, paramName, no_action, defaultSearchPath);
	}

	static bool fileButton(RenderingBase::Parameters& params,
			const std::string& buttonName,
			const std::string& keyName,
			const char* types,
			const std::string& paramName,
			std::function<void(std::string, std::string, std::string)> action,
			const std::string& defaultSearchPath=""){
		bool drag_drop = false;

		if (ImGui::Button((ICON_FA_FOLDER_OPEN " " + buttonName).c_str())) {
			if(defaultSearchPath != ""){
				params.getString("FileSearchDir") = defaultSearchPath;
			}
			ImGuiFileDialog::Instance()->OpenDialog(
					keyName.c_str(),
					(ICON_FA_FOLDER_OPEN " " + buttonName).c_str(), types,
					params.getString("FileSearchDir", ".").c_str(), "");
		}
		if(ImGui::IsItemHovered() && filesDropped){
			params.getString(paramName) = droppedFiles.at(0);
			drag_drop = true;
		}
		ImGui::SameLine();
		ImGui::TextColored(ImVec4(0,1,0,1), "%s", params.getString(paramName).c_str());

		std::function<void(std::string, std::string, std::string)> default_action = [&params](std::string paramsKey, std::string path, std::string filePath){
			params.getString(paramsKey) = path;
			params.getString("FileSearchDir") = filePath;
		};

		registeredDialogs[keyName] = DialogAction{paramName, keyName, action, default_action};

		return drag_drop;
	}

	static void resetDroppedFiles(){
		filesDropped = false;
	}

	static void OpenDialog(){


		for(const auto& v : registeredDialogs){
			const std::string& paramsKey = v.first;
			const DialogAction& action = v.second;

			if (ImGuiFileDialog::Instance()->Display(action.keyName)) {
				if (ImGuiFileDialog::Instance()->IsOk()) {
					std::string filePathName =
							ImGuiFileDialog::Instance()->GetFilePathName();
					std::string filePath =
							ImGuiFileDialog::Instance()->GetCurrentPath();
					action.default_action(paramsKey, filePathName, filePath);
					action.action(paramsKey, filePathName, filePath);
				}

				ImGuiFileDialog::Instance()->Close();
			}
		}
	}

private:
	static bool filesDropped;
	static std::vector<std::string> droppedFiles;

	struct DialogAction{
		std::string paramName;
		std::string keyName;
		std::function<void(std::string, std::string, std::string)> action;
		std::function<void(std::string, std::string, std::string)> default_action;
	};

	static std::unordered_map<std::string, DialogAction> registeredDialogs;
};



#endif /* SEQUENCE_FILEBUTTON_H_ */
