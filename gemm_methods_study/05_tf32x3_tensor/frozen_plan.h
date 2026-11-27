#pragma once
#include <map>
#include <sstream>
#include <cstdlib>
inline void choose_frozen(int M,int N,int K,int& id,int& chunk){
 if(!M||!N)return;static std::map<std::tuple<int,int,int>,std::pair<int,int>> table;static bool loaded=false;
 if(!loaded){std::ifstream f("kernel9_plan.csv");std::string s;while(std::getline(f,s)){std::replace(s.begin(),s.end(),',',' ');std::istringstream in(s);int m,n,k,i,c;if(in>>m>>n>>k>>i>>c)table[{m,n,k}]={i,c};}loaded=true;}
 auto it=table.find({M,N,K});if(it==table.end()){if(std::getenv("METHOD_SMOKE")){id=8;chunk=K?K:1;return;}throw std::runtime_error("Missing frozen plan");}id=it->second.first;chunk=it->second.second;
}
