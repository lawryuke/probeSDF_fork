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

#ifndef SEQUENCE_ASYNCLOADER_H_
#define SEQUENCE_ASYNCLOADER_H_

#include <iostream>
#include <latch>
#include <chrono>
#include <sstream>

#include <mutex>
#include <condition_variable>
#include <list>
#include <functional>
#include <atomic>
#include <thread>
#include <memory>

template<typename T>
class ThreadSafeQueue{
public:
	ThreadSafeQueue(){
	}
	virtual ~ThreadSafeQueue(){
	}

	ThreadSafeQueue(const ThreadSafeQueue&) = delete;
	ThreadSafeQueue(ThreadSafeQueue&&) = delete;

	ThreadSafeQueue& operator=(const ThreadSafeQueue&) = delete;
	ThreadSafeQueue& operator=(ThreadSafeQueue&&) = delete;


	size_t push(T&& task);
	size_t get(T& task, const std::chrono::milliseconds& timeout, bool& success);
	size_t size() const;

	std::list<T>& getContainer();
private:
	mutable std::mutex queue_mutex;
	std::condition_variable queue_condition;
	std::list<T> queue;
};

class AsyncLoader {
public:
	AsyncLoader(int threads=std::thread::hardware_concurrency());
	virtual ~AsyncLoader();

	AsyncLoader(const AsyncLoader&) = delete;
	AsyncLoader(AsyncLoader&&) = delete;

	AsyncLoader& operator=(const AsyncLoader&) = delete;
	AsyncLoader& operator=(AsyncLoader&&) = delete;

    inline void checkErrors();

	void exec(std::function<void()>&& f);
	std::chrono::milliseconds execAll(std::vector<std::function<void()>>& tasks);

	std::chrono::milliseconds parallelFor(std::function<void(int, int, int)> for_loop, int start, int stop);

private:
	size_t scheduleTask(std::function<void()>&& task, ThreadSafeQueue<int>* results);
	void thread_loop(int ID);

	std::atomic_bool should_exit = false;
    std::atomic_bool error_occured = false;
	std::atomic_int items_stored = 0;// tasks + results
	std::vector<std::thread> threads;
	ThreadSafeQueue<std::function<void()>> tasks;
};

////// Implementation ////////////////////


inline AsyncLoader::AsyncLoader(int threads) {

	for (int ID = 0; ID < threads; ID++) {
		std::function < void() > f = [this, ID]() {
			this->thread_loop(ID);
		};
		this->threads.emplace_back(f);
	}
}

inline AsyncLoader::~AsyncLoader() {
    if(!error_occured){
        ThreadSafeQueue<int> l;
        exec([&](){
            l.push(-1);
        });

        // make sure all previous tasks have been started
        int completed = 0;
        while(completed == 0){
            int res;
            bool success;
            l.get(res, std::chrono::milliseconds(1000), success);
            if(success){
                completed++;
            }
        }
        // At this point, all tasks should have terminated unless some were added by concurrently running tasks
    }

	should_exit = true;
	for (std::thread &thread : threads) {
		thread.join();
	}
	std::cout << "Async loader deleted." << std::endl;

	if(tasks.size() > 0){
		std::cout << tasks.size() <<" tasks remaining." << std::endl;
	}
}


inline void AsyncLoader::exec(std::function<void()> &&f) {
    if(error_occured){
        throw std::runtime_error("An error has occured in the async loader");
    }
	tasks.push(std::move(f));
}

inline std::chrono::milliseconds AsyncLoader::execAll(
		std::vector<std::function<void()>> &tasks) {
    if(error_occured){
        throw std::runtime_error("An error has occured in the async loader");
    }

	ThreadSafeQueue<int> l;
	for(auto& t : tasks){
		this->tasks.push([&](){
			t();
			l.push(0);
		});
	}

	int completed = 0;
	auto t0 = std::chrono::system_clock::now();
	while(completed < (int)tasks.size()){
		int res;
		bool success;
		l.get(res, std::chrono::milliseconds(1000), success);
		if(success){
			completed++;
		}
	}
	auto t1 = std::chrono::system_clock::now();

	return std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0);
}

inline std::chrono::milliseconds AsyncLoader::parallelFor(
		std::function<void(int, int, int)> for_loop, int start, int stop) {
    if(error_occured){
        throw std::runtime_error("An error has occured in the async loader");
    }

	std::vector<std::function<void()>> tasks;
	tasks.reserve(threads.size());
	for(int i=0; i<(int)threads.size(); i++){
		tasks.push_back([&, i](){
			//for_loop(start + i, stop, threads.size());

			int a = start + (stop - start) * i / (int)threads.size();
			int b = start + (stop - start) * (i+1) / (int)threads.size();

			for_loop(a, b, 1);
		});
	}

	return execAll(tasks);

}

inline void AsyncLoader::thread_loop(int ID) {

	std::chrono::milliseconds timeout(1000);
	while (!should_exit) {
		if (should_exit) {
			break;
		}

		std::function<void()> task;
		//size_t remaining =
		bool success = false;
		tasks.get(task, timeout, success);


		if (success) {
			try{
				task();
			} catch(std::string& s){
				std::stringstream ss;
				ss <<"An exception occurred in thread " <<ID <<": " <<std::endl;
				ss <<s <<std::endl;
				std::cout <<ss.str() <<std::endl;
                should_exit = true;
                error_occured = true;
			}
		}

	}
}

void AsyncLoader::checkErrors() {
    if(error_occured){
        throw std::runtime_error("An error has occured in the async loader");
    }
}

template<typename T>
size_t ThreadSafeQueue<T>::push(T &&task) {
	size_t s = 0;
	{
		std::unique_lock < std::mutex > lock(queue_mutex);
		queue.emplace_back(std::move(task));
		s = queue.size();
	}
	queue_condition.notify_one();
	return s;
}

template<typename T>
size_t ThreadSafeQueue<T>::get(T &task,
		const std::chrono::milliseconds &timeout, bool &success) {
	std::unique_lock < std::mutex > lock(queue_mutex);

	success = queue_condition.wait_for(lock, timeout, [this]() {
		return !queue.empty();
	});

	if (success) {
		task = std::move(queue.front());
		queue.erase(queue.begin());
	}

	return queue.size();
}

template<typename T>
size_t ThreadSafeQueue<T>::size() const {
	std::unique_lock < std::mutex > lock(queue_mutex);
	return queue.size();
}

template<typename T>
std::list<T>& ThreadSafeQueue<T>::getContainer() {
	return queue;
}

#endif /* SEQUENCE_ASYNCLOADER_H_ */
