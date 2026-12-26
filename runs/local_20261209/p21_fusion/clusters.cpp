// Sorted, class-specific, greedy WBF assignment. Keep final averaging in numpy.
#include <algorithm>
#include <vector>
struct Group {
    double rep[4], sum[4], weight, area;
};
static inline double extent(double b,double a) {return std::max(0.,b-a);}
extern "C" __declspec(dllexport) int assign_sorted(const double* rows,int n,int* ids) {
    std::vector<Group> groups;
    groups.reserve(n);
    for(int i=0;i<n;i++) {
        const double* b=rows+6*i;
        const double area=extent(b[2],b[0])*extent(b[3],b[1]);
        double maximum=-1.;
        int chosen=-1;
        for(int j=0;j<(int)groups.size();j++) {
            const auto& g=groups[j];
            double w=extent(std::min(g.rep[2],b[2]),std::max(g.rep[0],b[0]));
            if(!w) continue;
            double h=extent(std::min(g.rep[3],b[3]),std::max(g.rep[1],b[1]));
            double intersection=w*h;
            double iou=intersection/std::max(1e-9,area+g.area-intersection);
            if(iou>maximum){maximum=iou; chosen=j;}
        }
        if(maximum<.75) {
            chosen=(int)groups.size();
            Group g{};
            g.area=area;
            g.weight=b[4];
            for(int k=0;k<4;k++){g.rep[k]=b[k]; g.sum[k]=b[k]*b[4];}
            groups.push_back(g);
        }else{
            auto& g=groups[chosen];
            g.weight+=b[4];
            for(int k=0;k<4;k++){g.sum[k]+=b[k]*b[4];g.rep[k]=g.sum[k]/g.weight;}
            g.area=extent(g.rep[2],g.rep[0])*extent(g.rep[3],g.rep[1]);
        }
        ids[i]=chosen;
    }
    return (int)groups.size();
}

// AP for one class at one IoU threshold. Only true detections can raise precision.
extern "C" __declspec(dllexport) void boot(const int* idx,const unsigned char* tp,int n,
    const int* weights,int width,const int* totals,int draws,const double* grid,double* output) {
    std::vector<int> hits;
    std::vector<double> precision;
    for(int i=0;i<draws;i++) {
        output[i]=0;
        if(!totals[i]) continue;
        hits.clear(); precision.clear();
        int count=0, positives=0;
        for(int j=0;j<n;j++) {
            int k=weights[i*width+idx[j]];
            count+=k;
            if(k && tp[j]){
                positives+=k;
                hits.push_back(positives);
                precision.push_back(double(positives)/count);
            }
        }
        for(int j=int(hits.size())-2;j>=0;j--)
            precision[j]=std::max(precision[j],precision[j+1]);
        int j=0;
        for(int g=0;g<=100;g++) {
            while(j<int(hits.size()) && double(hits[j])/totals[i]<grid[g]) j++;
            if(j==int(hits.size())) break;
            output[i]+=precision[j]/101.;
        }
    }
}
