using DataFrames
using CSV
using Statistics
using GLM
using Distributions
using CategoricalArrays
using FixedEffectModels


root = normpath(joinpath(@__DIR__, "..", ".."))
mkpath(root * "/work/dff")   # git-ignored, so absent in a fresh clone
include(root*"/scripts/1_prep_dff/tag_offered.jl")

df = DataFrame(CSV.File(root * "/data/data_allstores.csv"))
rename!(df,[:quantity => :q, :price => :p, :custcoun => :mkt_size,:prod_id => :product_id])



#Observe that week is not sequential
#df.ones .= 1
#gdf = combine(groupby(df, [:product_id,:store]), [:ones => sum,:week=>minimum,:week=>maximum])
#gdf.weeks_range = gdf.week_maximum - gdf.week_minimum .+ 1
#gdf


df.mc = (100 .- df.regular_profit).*df.regular_price ./ 100

nm = names(df)
prod_dumm_names = Symbol.(nm[findall(contains.(nm,"prod_dumm"))])

select!(df,vcat([:product_id,:store,:week,:mkt_size,:lent,:near_lent,:q,:p,:mc,:totalQ],prod_dumm_names))

df = tag_offered(df)
#To find offered products:
#df.offered = (df.q .> 0) .| (df.pval .> 0.05)

sort!(df,[:store,:week,:product_id])
CSV.write(root * "/work/dff/dff_tagged_offered.csv",df)

cf = deepcopy(df[!,[:store,:week,:product_id,:q,:pval]])
cf[!,:offered] = 1*((cf.q .> 0) .| (cf.pval .> 0.05) .| (cf.product_id .==0))
cf = cf[!,[:store,:week,:product_id,:offered]]
CSV.write(root * "/work/dff/dff_offer_tags.csv",cf)

#Preserve product dummy information before deleting.
#This ensures we create our product dummies in the same way Gandhi et al. do.
pf = deepcopy(unique(select(df, r"prod"),:product_id))

select!(df,[:product_id,:store,:week,:mkt_size,:lent,:near_lent,:q,:p,:mc,:pval,:avg_q_around])

# Label products as chainwide-offered in the CURRENT period (week)
# If total sales for (product_id, week) across all stores is zero, treat as not offered that period.
period_product_sales = combine(groupby(df, [:product_id, :week]), :q => sum => :total_q_period)
df = leftjoin(df, period_product_sales, on=[:product_id, :week])
df.offered_chainwide_period = df.total_q_period .> 0
select!(df, Not(:total_q_period))

#Summarize result
#df_zeros = df[df.q .==0,:]
#n = size(df_zeros,1)
#p = plot(sort(df_zeros.pval), (1:n)./n, 
#    xlabel = "pval", ylabel = "Share of zeros", 
#    title = "empirical CDF", label = "",xlim =[0,0.1])

#Create outside option
gdf = combine(groupby(df, [:store,:week,:lent,:near_lent]), :q .=> sum .=> :q, :mkt_size .=> first .=> :mkt_size)
gdf.product_id .= 0
gdf.p .= 0.0
gdf.q .= gdf.mkt_size - gdf.q
gdf.mc .= 0.0
gdf.avg_q_around .= NaN
gdf.pval .= 1.0
gdf.offered_chainwide_period .= true

df = vcat(df,gdf)

#Create market ID
df.mkt_id = groupby(df, [:store,:week]).groups

# Add simple differentiation-style IVs: difference from market-level sum
gdf = groupby(select(df,[:store,:week,:mc]), [:store,:week])
gdf = combine(gdf, :mc .=> sum)
df = innerjoin(df, gdf, on = [:store,:week])

df.diff_mc = (df.mc - df.mc_sum).^2
select!(df,Not(:mc_sum))

df.s_sample = df.q ./ df.mkt_size


df.x1 = 1*(df.product_id .!= 0)
df.x2 = cdf.(Normal(0,1),(df.week .- mean(df.week))./std(df.week))

df = leftjoin(df,pf,on=:product_id) #product dummies will be missing for the outside option

sort!(df,[:store,:week,:product_id])
CSV.write(root * "/work/dff/dff_processed.csv",df)
