#include "lis/thread_pool.h"

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    lis_work_fn work_fn;
    void *context;
    size_t start;
    size_t count;
} lis_work_item;

typedef struct {
    pthread_t thread;
    pthread_mutex_t mutex;
    pthread_cond_t cond_work;
    pthread_cond_t cond_done;
    lis_work_item item;
    int has_work;
    int shutdown;
} lis_worker;

struct lis_thread_pool {
    size_t thread_count;
    lis_worker *workers;
};

static void *lis_worker_loop(void *arg)
{
    lis_worker *worker = (lis_worker *)arg;

    pthread_mutex_lock(&worker->mutex);
    for (;;) {
        while (!worker->has_work && !worker->shutdown) {
            pthread_cond_wait(&worker->cond_work, &worker->mutex);
        }
        if (worker->shutdown && !worker->has_work) {
            break;
        }
        {
            lis_work_item item = worker->item;

            pthread_mutex_unlock(&worker->mutex);
            item.work_fn(item.start, item.count, item.context);
            pthread_mutex_lock(&worker->mutex);
        }
        worker->has_work = 0;
        pthread_cond_signal(&worker->cond_done);
    }
    pthread_mutex_unlock(&worker->mutex);
    return NULL;
}

/* Undo only the completed steps of the current worker. Earlier workers
 * belong to the pool and remain independently joinable. */
static lis_status lis_worker_start(lis_worker *worker)
{
    int rc = pthread_mutex_init(&worker->mutex, NULL);
    int cleanup_failed = 0;

    if (rc != 0) goto failed;
    rc = pthread_cond_init(&worker->cond_work, NULL);
    if (rc != 0) goto destroy_mutex;
    rc = pthread_cond_init(&worker->cond_done, NULL);
    if (rc != 0) goto destroy_work;
    rc = pthread_create(&worker->thread, NULL, lis_worker_loop, worker);
    if (rc == 0) return LIS_STATUS_OK;

    cleanup_failed = pthread_cond_destroy(&worker->cond_done) != 0;
destroy_work:
    cleanup_failed |= pthread_cond_destroy(&worker->cond_work) != 0;
destroy_mutex:
    cleanup_failed |= pthread_mutex_destroy(&worker->mutex) != 0;
failed:
    if (cleanup_failed) return LIS_STATUS_CLEANUP_FAILED;
    return rc == ENOMEM ? LIS_STATUS_NO_MEMORY : LIS_STATUS_BAD_STATE;
}

static lis_status lis_worker_shutdown(lis_worker *worker)
{
    int failed;

    if (pthread_mutex_lock(&worker->mutex) != 0) {
        return LIS_STATUS_CLEANUP_FAILED;
    }
    worker->shutdown = 1;
    failed = pthread_cond_signal(&worker->cond_work) != 0;
    failed |= pthread_mutex_unlock(&worker->mutex) != 0;
    if (failed || pthread_join(worker->thread, NULL) != 0) {
        return LIS_STATUS_CLEANUP_FAILED;
    }
    failed = pthread_cond_destroy(&worker->cond_done) != 0;
    failed |= pthread_cond_destroy(&worker->cond_work) != 0;
    failed |= pthread_mutex_destroy(&worker->mutex) != 0;
    return failed ? LIS_STATUS_CLEANUP_FAILED : LIS_STATUS_OK;
}

static lis_status lis_pool_release(lis_thread_pool *pool, lis_status status)
{
    if (pool->workers != NULL) {
        while (pool->thread_count != 0) {
            lis_worker *worker = &pool->workers[--pool->thread_count];
            if (lis_worker_shutdown(worker) != LIS_STATUS_OK) {
                status = LIS_STATUS_CLEANUP_FAILED;
            }
        }
        /* An unjoined worker may still reference this array. */
        if (status != LIS_STATUS_CLEANUP_FAILED) {
            free(pool->workers);
        }
    }
    free(pool);
    return status;
}

static void lis_worker_submit(lis_worker *worker, const lis_work_item *item)
{
    pthread_mutex_lock(&worker->mutex);
    worker->item = *item;
    worker->has_work = 1;
    pthread_cond_signal(&worker->cond_work);
    pthread_mutex_unlock(&worker->mutex);
}

static void lis_worker_wait(lis_worker *worker)
{
    pthread_mutex_lock(&worker->mutex);
    while (worker->has_work) {
        pthread_cond_wait(&worker->cond_done, &worker->mutex);
    }
    pthread_mutex_unlock(&worker->mutex);
}

lis_status lis_thread_pool_init(lis_thread_pool **out_pool,
                                size_t thread_count)
{
    lis_thread_pool *pool = NULL;

    if (out_pool == NULL) {
        return LIS_STATUS_INVALID_ARGUMENT;
    }
    *out_pool = NULL;
    if (thread_count == 0) {
        return LIS_STATUS_INVALID_ARGUMENT;
    }
    if (thread_count > SIZE_MAX / sizeof(lis_worker)) {
        return LIS_STATUS_OVERFLOW;
    }

    pool = calloc(1, sizeof(*pool));
    if (pool == NULL) {
        return LIS_STATUS_NO_MEMORY;
    }
    if (thread_count == 1) {
        pool->thread_count = 1;
        pool->workers = NULL;
        *out_pool = pool;
        return LIS_STATUS_OK;
    }

    pool->workers = calloc(thread_count, sizeof(*pool->workers));
    if (pool->workers == NULL) {
        free(pool);
        return LIS_STATUS_NO_MEMORY;
    }
    while (pool->thread_count < thread_count) {
        lis_status status = lis_worker_start(&pool->workers[pool->thread_count]);

        if (status != LIS_STATUS_OK) {
            return lis_pool_release(pool, status);
        }
        ++pool->thread_count;
    }

    *out_pool = pool;
    return LIS_STATUS_OK;
}

lis_status lis_thread_pool_destroy(lis_thread_pool **pool)
{
    lis_thread_pool *p;

    if (pool == NULL || *pool == NULL) {
        return LIS_STATUS_OK;
    }
    p = *pool;
    *pool = NULL;
    return lis_pool_release(p, LIS_STATUS_OK);
}

lis_status lis_thread_pool_dispatch(lis_thread_pool *pool, size_t total,
                                    lis_work_fn work_fn, void *context)
{
    size_t chunk_count;
    size_t base_chunk;
    size_t remainder;
    size_t offset;
    size_t index;

    if (pool == NULL || work_fn == NULL) {
        return LIS_STATUS_INVALID_ARGUMENT;
    }
    if (total == 0) {
        return LIS_STATUS_OK;
    }

    /* Single-thread fast path: call directly, no dispatch overhead. */
    if (pool->thread_count == 1) {
        work_fn(0, total, context);
        return LIS_STATUS_OK;
    }

    chunk_count = (total < pool->thread_count) ? total : pool->thread_count;
    base_chunk = total / chunk_count;
    remainder = total % chunk_count;
    offset = 0;

    for (index = 0; index < chunk_count; ++index) {
        lis_work_item item;
        size_t count = base_chunk + (index < remainder ? 1 : 0);

        item.work_fn = work_fn;
        item.context = context;
        item.start = offset;
        item.count = count;
        lis_worker_submit(&pool->workers[index], &item);
        offset += count;
    }
    for (index = 0; index < chunk_count; ++index) {
        lis_worker_wait(&pool->workers[index]);
    }

    return LIS_STATUS_OK;
}

size_t lis_thread_pool_thread_count(const lis_thread_pool *pool)
{
    if (pool == NULL) {
        return 0;
    }
    return pool->thread_count;
}
