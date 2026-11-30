clear

% Run from anywhere. Needs the authors' replication package (doi 10.3982/QE1593) at <repo>/gandhi_matlab/ and
% work/dff/dff_offer_tags.csv (written by scripts/1_prep_dff/process_dff.jl).
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
global n;
restoredefaultpath;
diary off
diary(fullfile(root, 'work', 'main_fullsample_converge.log'));
diary on
cd(fullfile(root, 'gandhi_matlab'));
addpath(fullfile(root, 'gandhi_matlab', 'replication files to QE 2022', 'empirical application'))
addpath(fileparts(mfilename('fullpath')))      % test_stat2.m

dff_offer_tags = readtable(fullfile(root, "work", "dff", "dff_offer_tags.csv"));
dff_offer_tags = renamevars(dff_offer_tags,'product_id','prod_id');


res = table();


kz = ["offered","none","all"];
for i = 1:3
    keep_zeros = kz(i);
    
    load data_allstores
    
    data = join(dff_offer_tags, data);
    
    if matches(keep_zeros,"offered")
        data = data(data.offered>0,:);
    elseif matches(keep_zeros,"none")
        data = data(data.quantity>0,:);
    else
        assert(matches(keep_zeros,"all"));
    end
    
    %Not in Gandhi code: sort data
    %This is not necessary for estimation, but makes all estimation objects
    %directly comparable to Julia
    data = sortrows(data,{'store','week','prod_id'});
    rng(0);
    
    n = size(data.mk_id,1);
    prod_dumm = data{:,22:70};
    prod_dumm(:,sum(prod_dumm)==0) = [];
    
    %iota's
    iota_u = 2;
    iota_l = eps;
    
    %set parameters
    data.sale5 = data.price <= .95*data.regular_price;
    X = [data.week ones(n,1) prod_dumm(:,1:end-1)];
    
    sele = data.s_j>0;
    delta_sele = log(data.s_j(sele)./data.s_0(sele)); 
    beta_ES = regress(delta_sele, [data.price(sele,:) X(sele,:)]);
    
    %bounds on delta
    
    delta_u = log(data.quantity + iota_u) - log((data.custcoun - data.totalQ));
    delta_l = log(data.quantity + iota_l) - log((data.custcoun - data.totalQ));
    
    n_T = 23727;  %from stata count
    r1 = 5;
    r3 = 45;
    %--------------------------------------------------------------------------
    %contruct g functions
    %--------------------------------------------------------------------------
    n_g_dumm = size(X,2);
    mc = (100-data.regular_profit).*data.regular_price/100;
    r2 = (2:2:2*r1)';
    n_g1 = (sum(r2));
    n_prod = size(prod_dumm,2);
    n_g2 = n_g1*(n_prod-1);
    g2 = sparse(n,n_g2);
    weig_g2 = zeros(n_g2,1);
    for i = 1:(n_prod-1)
        [weig_g_tmp,g_tmp]= g_func(mc.*prod_dumm(:,i),r1);
        g2(:,(i-1)*n_g1+1:i*n_g1) = g_tmp;
        weig_g2((i-1)*n_g1+1:i*n_g1) = weig_g_tmp;
    end
    time_rescale = normcdf((data.week - mean(data.week))./std(data.week));
    
    [weig_g3, g3]= g_func(mc,r3);
    g = [time_rescale X(:,2:end) g2 g3];
    weig_g = [(ones(n_g_dumm,1))*max(weig_g2); weig_g2; weig_g3];
    
    clear g2 weig_g2 weig_g3 g3 weig_g_tmp g_tmp
    %--------------------------------------------------------------------------
    %point estimate
    %--------------------------------------------------------------------------
    y_u = delta_u;
    y_l = -delta_l;
    
    Y_sum = g'*[y_l y_u];
    X_sum = g'*[-data.price -X data.price X];
    
    beta_0 = [-0.929248870102437;0.000672645483267224;-3.12815009145727;-3.00798973106391;-3.18686761867381;-2.36620709792062;-3.61263083002050;-1.76003212365302;-2.93144014401318;-4.87421864913383;-2.90270392798847;-4.16509304201619;-1.78420116510864;-3.47023445371114;-4.56813264525101;-2.83551079699813;-2.92426467482378;-3.59677055712942;-2.84364839746955;-10.8739144551302;-4.31470166571622;-1.86582188329857;-3.02644918740742;-4.33618976333776;-2.63127583298529;-2.19661627239949;-2.42769529120433;-4.27277253877749;-3.76858439467670;-3.07432774032638;-3.24499756184541;-6.33803011031305;-4.57356877907708;-3.13772830611260;-3.25815682745475;-1.24096548626195;-3.27795384222862;-3.17917368486489;-2.00897351204891;-3.30972525776329;-3.32962799379965;-3.92730783190190;-3.64264026318645;-2.38118160206396;-3.40479327801167;-2.46128183794708;-5.90235607043445;-3.69648100791783;-2.80652140758116;-2.30653591885325;-2.11163196796834];
    
    maxiter = 1e4;
    [beta_est_low_iter, val_est_low_iter] = test_stat2((1/(n_T^0.5))*Y_sum,(1/(n_T^0.5))*X_sum,[-3;beta_0(2:end)],weig_g,maxiter);
    beta_est_low_iter
    
    maxiter = 3e6;
    [beta_est, val_est] = test_stat2((1/(n_T^0.5))*Y_sum,(1/(n_T^0.5))*X_sum,[-3;beta_0(2:end)],weig_g,maxiter);
    beta_est

    C = {keep_zeros,beta_est(1),beta_est_low_iter(1),val_est,val_est_low_iter};
    T = cell2table(C,'VariableNames',{'keep_zeros','beta_est','beta_est_low_iter','val_est','val_est_low_iter'});
    res = [res;T];
        
end

res
