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

#ifndef SRC_RENDERING_BASE_INTROSPECTION_H_
#define SRC_RENDERING_BASE_INTROSPECTION_H_

#include "../opengl_loader/glad/glad.h"

#include <unordered_set>
#include <string>

namespace RenderingBase {

std::string prettyPrintMem(size_t bytes);
int getBytesPerTexel(GLenum internalFormat);
std::string getFormatName(GLenum internalFormat);

class Introspection {
public:
	static void addTexture(GLuint ID);
	static void removeTexture(GLuint ID);
	static void addBuffer(GLuint ID);
	static void removeBuffer(GLuint ID);

	static void inspectObjects();

private:

	static std::unordered_set<GLuint> textures;
	static std::unordered_set<GLuint> buffers;


};

} /* namespace RenderingBase */

#endif /* SRC_RENDERING_BASE_INTROSPECTION_H_ */
