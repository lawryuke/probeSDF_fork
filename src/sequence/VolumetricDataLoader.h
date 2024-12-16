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

#ifndef MYPROJECT_VOLUMETRICDATALOADER_H
#define MYPROJECT_VOLUMETRICDATALOADER_H

#include <string>
#include "DataManager.h"
#include "ReconstructionVolume.h"
#include "DifferentialRendering.h"
#include "SparseGrid.h"
#include <streambuf>


class contiguous_streambuf final: public std::basic_streambuf<char> {
private:
    typedef std::basic_streambuf<char> super_type;
public:
    typedef typename super_type::traits_type traits_type;

    contiguous_streambuf(std::vector<char>&& vec) noexcept:
            super_type(),
            vec( std::move(vec) )
    {
        char *buff = const_cast<char*>( this->vec.data() );
        this->setg( buff , buff, buff + this->vec.size() );
        this->setp(buff, buff + this->vec.size());
    }

    virtual std::streamsize xsgetn(char* __s, std::streamsize __n) override
    {
        if(0 == __n)
            return 0;
        if( (this->gptr() + __n) >= this->egptr() ) {
            __n =  this->egptr() - this->gptr();
            if(0 == __n && !traits_type::not_eof( this->underflow() ) )
                return -1;
        }
        std::memmove( static_cast<void*>(__s), this->gptr(), __n);
        this->gbump( static_cast<int>(__n) );
        return __n;
    }

    virtual int pbackfail(int __c) override
    {
        char_type *pos = this->gptr() - 1;
        *pos = traits_type::to_char_type( __c );
        this->pbump(-1);
        return 1;
    }

    virtual int underflow() override
    {
        return traits_type::eof();
    }

    virtual std::streamsize showmanyc() override
    {
        return static_cast<std::streamsize>( this->egptr() - this->gptr() );
    }

    virtual pos_type seekoff(off_type pos, std::ios_base::seekdir way, std::ios_base::openmode mode) override{
#ifdef WIN32
        char *buff = const_cast<char*>( this->vec.data() );
        char* first = buff;
        char* next = gptr();
        char* last = buff + this->vec.size();
        if(way == std::ios_base::beg){
            next = first + pos;
        }else if(way == std::ios_base::cur){
            next = next + pos;
        }else{ // end
            next = last + pos;
        }
        setg(first, next, last);
        return next - first;
#else
        if(way == std::ios_base::beg){
            _M_in_cur = _M_in_beg + pos;
        }else if(way == std::ios_base::cur){
            _M_in_cur = _M_in_cur + pos;
        }else{ // end
            _M_in_cur = _M_in_end + pos;
        }
        return _M_in_cur - _M_in_beg;
#endif
    }
    virtual pos_type seekpos(pos_type pos, std::ios_base::openmode which) override{
        throw std::invalid_argument("not implemented");
        return pos;
    }

    virtual ~contiguous_streambuf() override
    {}

    size_t getSize(){
        return vec.size();
    }

    char* getPtr(){
        return vec.data();
    }
private:
    std::vector<char> vec;
};

class contiguous_istream final: public std::basic_istream<char> {
    contiguous_istream(const contiguous_istream&) = delete;
    contiguous_istream& operator=(const contiguous_istream&) = delete;
private:
    typedef std::basic_istream<char> super_type;
public:
    contiguous_istream(std::vector<char>&& vec):
            super_type( nullptr ),
            sb_(nullptr)
    {
        sb_ = new contiguous_streambuf(std::move(vec));
        this->init( sb_ );
    }

    contiguous_istream(contiguous_istream&& other) = delete;
    contiguous_istream& operator=(contiguous_istream&& rhs) = delete;

    virtual ~contiguous_istream() override {
        delete sb_;
    }

    size_t getSize(){
        return sb_->getSize();
    }

    char* getPtr(){
        return sb_->getPtr();
    }

private:
    contiguous_streambuf *sb_;
};

class VolumetricDataLoader {

public:

    static void exportVolumetricData(
            AsyncLoader& async,
            DataManager &dataManager,
            SparseGrid& grid,
            const std::string &path,
            int beginID,
            int endID,
            int timestamp);

    struct VolumetricDataLoadingRequest{
        int timestamp;
        std::string path;
        bool file_exists;
        double decompress_time_ms;
        std::atomic_flag decompressed;
        std::atomic_flag uploaded2gpu;
        bool isBeingUploaded;
        double upload_time_ms = 0.0f;
        std::unique_ptr<contiguous_istream> f;

        std::shared_ptr<BindlessBuffer<char>> glBuff;

        void reset(std::string volPath){
            path = volPath;
            file_exists = false;
            decompress_time_ms =  0.0;
            decompressed.clear();
            f = nullptr;
        }
    };

    static void importVolumetricData(
            AsyncLoader& async,
            std::shared_ptr<VolumetricDataLoadingRequest>& request);

    static void uploadVolumetricData(SharedContext& sharedContext,
                                     std::shared_ptr<VolumetricDataLoadingRequest>& request,
                                     SparseGrid& grid,
                                     SparseGrid::GridFileData& gridFileData);

    static void finalSetupVolumetricData(
            DataManager& dataManager,
            DifferentialRendering& differentialRendering,
            SparseGrid& grid,
            SparseGrid::GridFileData& gridFileData);

};


#endif //MYPROJECT_VOLUMETRICDATALOADER_H
