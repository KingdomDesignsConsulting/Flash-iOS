/* Model-free executable exercising the exact drain primitive.
 * P = request header/body complete, B = admitted, C = handler complete,
 * X = refused before dispatch. A is emitted only by flash_drain_finish.
 */
#include "flash_serve_drain.h"
#include <netinet/in.h>
#include <arpa/inet.h>
#include <stdio.h>
#include <signal.h>
static int byte(int fd,char *c) {
    ssize_t n;do {n=read(fd,c,1);} while(n<0&&errno==EINTR);
    return n==1?0:-1;
}
int main(void) {
    signal(SIGPIPE,SIG_IGN);
    if(flash_drain_init()<0||!flash_drain_enabled())return 2;
    int fd=socket(AF_INET,SOCK_STREAM,0);
    if(fd<0)return 3;
    struct sockaddr_in addr={0};socklen_t len=sizeof(addr);
    addr.sin_family=AF_INET;
    if(inet_pton(AF_INET,"127.0.0.1",&addr.sin_addr)!=1)return 3;
    if(bind(fd,(struct sockaddr *)&addr,sizeof(addr))<0||listen(fd,8)<0||
       getsockname(fd,(struct sockaddr *)&addr,&len)<0)return 4;
    int flags=fcntl(fd,F_GETFL);
    if(flags<0||fcntl(fd,F_SETFL,flags|O_NONBLOCK)<0)return 5;
    printf("%u\n",(unsigned)ntohs(addr.sin_port));fflush(stdout);
    if(flash_drain_send('R')<0)return 6;
    for(;;) {
        int state=flash_drain_wait(fd);
        if(state!=FLASH_DRAIN_OPEN){flash_drain_finish(fd,state);return 7;}
        int client=accept(fd,NULL,NULL);
        if(client<0){if(errno==EINTR||errno==EAGAIN||errno==EWOULDBLOCK)continue;return 8;}
        flags=fcntl(client,F_GETFL);
        if(flags<0||fcntl(client,F_SETFL,flags&~O_NONBLOCK)<0)return 9;
        char cmd;
        if(byte(client,&cmd)<0){close(client);continue;}
        state=flash_drain_pending();
        if(state!=FLASH_DRAIN_OPEN) {
            if(state==FLASH_DRAIN_REQUEST)(void)write(client,"X",1);
            close(client);flash_drain_finish(fd,state);return 7;
        }
        if(cmd!='P'||write(client,"B",1)!=1){close(client);continue;}
        if(byte(client,&cmd)==0&&cmd=='F')(void)write(client,"C",1);
        close(client);
    }
}
