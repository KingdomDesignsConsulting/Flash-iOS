/* One-shot admission barrier on a private inherited Unix socket.
 * D = request drain, R = listener ready, A = listener closed and handler idle.
 * Only the synchronous HTTP loop consumes D. No public control endpoint.
 */
#ifndef FLASH_SERVE_DRAIN_H
#define FLASH_SERVE_DRAIN_H
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>
enum { FLASH_DRAIN_ERROR=-1, FLASH_DRAIN_OPEN=0, FLASH_DRAIN_REQUEST=1 };
static int flash_drain_fd=-1;
static inline int flash_drain_init(void) {
    const char *s=getenv("FLASH_SERVE_DRAIN_FD");
    if (!s) return 0;
    if (!*s) return -1;
    for (const char *p=s;*p;++p) if (*p<'0'||*p>'9') return -1;
    char *end=NULL; errno=0;
    long n=strtol(s,&end,10);
    if(errno||*end||n<3||n>INT_MAX) return -1;
    int fd=(int)n,type=0,flags=fcntl(fd,F_GETFD);
    socklen_t len=sizeof(type);
    struct sockaddr_storage local,peer;
    socklen_t llen=sizeof(local),plen=sizeof(peer);
    if(flags<0||getsockopt(fd,SOL_SOCKET,SO_TYPE,&type,&len)<0||
       type!=SOCK_STREAM||getsockname(fd,(struct sockaddr *)&local,&llen)<0||
       getpeername(fd,(struct sockaddr *)&peer,&plen)<0||
       local.ss_family!=AF_UNIX||peer.ss_family!=AF_UNIX) return -1;
    if(fcntl(fd,F_SETFD,flags|FD_CLOEXEC)<0) return -1;
    int status=fcntl(fd,F_GETFL);
    if(status<0||fcntl(fd,F_SETFL,status|O_NONBLOCK)<0) return -1;
#ifdef SO_NOSIGPIPE
    int one=1;
    if(setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&one,sizeof(one))<0) return -1;
#endif
    flash_drain_fd=fd;
    return unsetenv("FLASH_SERVE_DRAIN_FD");
}
static inline int flash_drain_enabled(void) {return flash_drain_fd>=0;}
static inline int flash_drain_send(char value) {
    ssize_t n;
    do {
#ifdef MSG_NOSIGNAL
        n=send(flash_drain_fd,&value,1,MSG_NOSIGNAL);
#else
        n=send(flash_drain_fd,&value,1,0);
#endif
    } while(n<0&&errno==EINTR);
    return n==1?0:-1;
}
static inline int flash_drain_pending(void) {
    if(!flash_drain_enabled()) return FLASH_DRAIN_OPEN;
    char bytes[2]; ssize_t n;
    do {n=recv(flash_drain_fd,bytes,sizeof(bytes),0);} while(n<0&&errno==EINTR);
    if(n<0&&(errno==EAGAIN||errno==EWOULDBLOCK)) return FLASH_DRAIN_OPEN;
    return n==1&&bytes[0]=='D'?FLASH_DRAIN_REQUEST:FLASH_DRAIN_ERROR;
}
/* Control wins on simultaneous readiness; listener must be nonblocking. */
static inline int flash_drain_wait(int listener) {
    for(;;) {
        struct pollfd fds[2]={{flash_drain_fd,POLLIN,0},{listener,POLLIN,0}};
        int n=poll(fds,2,-1);
        if(n<0&&errno==EINTR) continue;
        if(n<0) return FLASH_DRAIN_ERROR;
        if(fds[0].revents) {
            if(fds[0].revents&(POLLERR|POLLHUP|POLLNVAL)) return FLASH_DRAIN_ERROR;
            int state=flash_drain_pending();
            if(state!=FLASH_DRAIN_OPEN) return state;
        }
        if(fds[1].revents&(POLLERR|POLLHUP|POLLNVAL)) return FLASH_DRAIN_ERROR;
        if(fds[1].revents&POLLIN) return FLASH_DRAIN_OPEN;
    }
}
/* Caller must have closed the accepted client and finished request cleanup.
 * Close the listener BEFORE ACK; queued unadmitted connections can reset.
 * Park until the owning supervisor terminates. Never reopen admission.
 */
static inline void flash_drain_finish(int listener,int state) {
    if(close(listener)<0) state=FLASH_DRAIN_ERROR;
    if(state==FLASH_DRAIN_REQUEST&&flash_drain_send('A')==0) {
        struct pollfd p={flash_drain_fd,POLLIN,0};
        while(poll(&p,1,-1)<0&&errno==EINTR) {}
    }
    close(flash_drain_fd);flash_drain_fd=-1;
}
#endif
