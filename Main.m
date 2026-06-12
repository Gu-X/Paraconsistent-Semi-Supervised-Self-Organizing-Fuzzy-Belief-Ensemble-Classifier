clear all
clc
close all
warning ('off','all');


load(['Example.mat'])
rng(42)
data=[DTra1;DTes1];
mind=min(data,[],1);
maxd=max(data,[],1);
seq=find(maxd-mind~=0);
DTra1=DTra1(:,seq);
DTes1=DTes1(:,seq);

deltac=0.2;
deltad=0.1;

[Ye]=PS3OFBE(DTra1,DTes1,DTes1,LTra1,deltac,deltad); 

ClassificatonAccuracy1=sum(sum(confusionmat(LTes1,Ye).*eye(length(unique(LTes1)))))/length(LTes1)

