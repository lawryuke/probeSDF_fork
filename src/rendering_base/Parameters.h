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

#ifndef SRC_PARAMETERS_H_
#define SRC_PARAMETERS_H_

#include <string>
#include <sstream>
#include <unordered_map>
#include <memory>
#include <vector>

#include "../glm/vec2.hpp"
#include "../glm/vec3.hpp"
#include "../glm/vec4.hpp"

namespace RenderingBase {

class Parameters {
public:
	Parameters(const std::string& className);
	virtual ~Parameters();

	Parameters extend(const std::string& className){
		return Parameters(this->className + "#" + className);
	}

	std::string& getString(const std::string &name, const std::string& defaultValue = "") const;
	int& getInt(const std::string &name, int defaultValue = 0) const;
	float& getFloat(const std::string &name, float defaultValue = 0) const;
	bool& getBool(const std::string &name, bool defaultValue = 0) const;
	glm::vec2& getVec2(const std::string &name, glm::vec2 defaultValue = glm::vec2(0)) const;
	glm::vec3& getVec3(const std::string &name, glm::vec3 defaultValue = glm::vec3(0)) const;
	glm::vec4& getVec4(const std::string &name, glm::vec4 defaultValue = glm::vec4(0)) const;
	glm::ivec4& getiVec4(const std::string &name, glm::ivec4 defaultValue = glm::ivec4(0)) const;

    struct CustomParam{
        virtual std::string toString() const = 0;
        virtual ~CustomParam(){};
    };

    std::unordered_map<std::string, std::shared_ptr<Parameters::CustomParam>>& getCustomParams() const;

    template<typename T>
    inline T* getArray(const std::string& name, int size) const{
        auto& m = getCustomParams();
        std::string n = name.find('#') == std::string::npos ? className + "#" + name : name;

        auto p = m.find(name);
        if (p == m.end()) {
            m[name].reset(new ParamsArray<T>(size));
        }
        auto* ptr = (ParamsArray<T>*)(m[name].get());
        return ptr->array.data();
    }

    template <typename T>
    struct TypeName
    {
        static std::string Get()
        {
            if (std::is_same<T, int>::value) return "int";
            else if (std::is_same<T, float>::value) return "float";
            else if (std::is_same<T, bool>::value) return "bool";
        }
    };


    template<typename T>
	struct ParamsArray : CustomParam{

        std::vector<T> array;

        ParamsArray(int size) : array(size) {
        };

        ParamsArray(const std::string& s) {
            std::stringstream ss = std::stringstream(s);
            std::string type, subtype;
            int size;
            ss >> type >> subtype >> size;
            array = std::vector<T>(size);
            for(int i=0; i<size; i++){
                T t;
                ss >> t;
                array[i] = t;
            }
        }

		std::string toString() const override {
            std::string s = "array " + TypeName<T>::Get() + " " + std::to_string(array.size()) + " ";
            for(const auto& t : array){
                s += std::to_string(t) + " ";
            }
            return s;
        }

        virtual ~ParamsArray() {
		}

	};

	void save(){
		writeParams();
	}
	void discard();

	void saveSubset(std::string path, std::vector<std::string> elements);
	void loadSubset(std::string path, std::vector<std::string> elements);
	void overwriteSubset(int argc, char* argv[]);

	static void setParamsFile(const std::string& path){
		Parameters::path = path;
	}

private:
	static std::string path;
	std::string className;

	template<typename T> T& getInternal(std::unordered_map<std::string, T>& m, std::string name, const T& defaultValue) const;
	static void readParams();
	static void writeParams();
};

} /* namespace Rendering */

#endif /* SRC_PARAMETERS_H_ */
