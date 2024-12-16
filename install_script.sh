mkdir libs
mkdir libs_install
cd libs

#Install zlib
git clone --depth 1 --branch v1.3 https://github.com/madler/zlib.git zlib
cd zlib
mkdir build
cd build
cmake -S .. -B . -DCMAKE_INSTALL_PREFIX:PATH=../../../libs_install
make -j install
cd ../../

# Install GLFW
git clone --depth 1 --branch 3.3.8 https://github.com/glfw/glfw.git glfw
cd glfw
mkdir build
cd build
cmake -S .. -B . -DBUILD_SHARED_LIBS=ON -DGLFW_BUILD_EXAMPLES=OFF -DGLFW_BUILD_TESTS=OFF -DGLFW_BUILD_DOCS=OFF -DCMAKE_INSTALL_PREFIX:PATH=../../../libs_install
make -j install
cd ../../

# Install Assimp
git clone --depth 1 --branch v5.2.5 https://github.com/assimp/assimp.git assimp
cd assimp
mkdir build
cd build
cmake -S .. -B . -DASSIMP_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX:PATH=../../../libs_install
make -j48 install
cd ../../

# Install Eigen
git clone --depth 1 --branch 3.4 https://gitlab.com/libeigen/eigen.git eigen
cd eigen
mkdir build
cd build
cmake -S .. -B . -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF -DCMAKE_INSTALL_PREFIX:PATH=../../../libs_install
make -j install
cd ../../

#Install OpenEXR
# git clone --depth 1 --branch v3.2.0 https://github.com/AcademySoftwareFoundation/openexr.git openexr
# cd openexr
# mkdir build
# cd build
# cmake -S .. -B . -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX:PATH=../../../libs_install
# make -j install
# cd ../../

cd ..
