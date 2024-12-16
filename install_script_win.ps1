# Run this from a developer command prompt so that cmake can find cl.exe

mkdir libs
mkdir libs_install

$install_dir = (Join-Path $pwd "/libs_install")

cd libs 

# Install ZLIB
git clone --depth 1 --branch v1.3 https://github.com/madler/zlib.git zlib
cd zlib
mkdir build
cd build
cmake -S .. -B . -DCMAKE_INSTALL_PREFIX:PATH="$install_dir"
cmake --build . --config Release --target INSTALL -j
cd ../../

# Install GLFW
git clone --depth 1 --branch 3.3.8 https://github.com/glfw/glfw.git glfw
cd glfw
mkdir build
cd build
cmake -S .. -B . -DBUILD_SHARED_LIBS=ON -DGLFW_BUILD_EXAMPLES=OFF -DGLFW_BUILD_TESTS=OFF -DGLFW_BUILD_DOCS=OFF -DCMAKE_INSTALL_PREFIX:PATH="$install_dir"
cmake --build . --config Release --target INSTALL -j
cd ../../

#  Install Assimp
git clone --depth 1 --branch v5.3.1 https://github.com/assimp/assimp.git assimp
cd assimp
mkdir build
cd build
cmake -S .. -B . -DASSIMP_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX:PATH="$install_dir"
cmake --build . --config Release --target INSTALL -j
cd ../../

# Install Eigen
git clone --depth 1 --branch 3.4 https://gitlab.com/libeigen/eigen.git eigen
cd eigen
mkdir build
cd build
cmake -S .. -B . -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF -DCMAKE_INSTALL_PREFIX:PATH="$install_dir"
cmake --build . --config Release --target INSTALL -j
cd ../../

# Install OpenEXR
# git clone --depth 1 --branch v3.2.0 https://github.com/AcademySoftwareFoundation/openexr.git openexr
# cd openexr
# mkdir build
# cd build
# cmake -S .. -B . -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX:PATH="$install_dir"
# cmake --build . --target INSTALL -j
# cd ../../

cd ..



