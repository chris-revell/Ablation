using DrWatson
using DiscreteCalculus
using CairoMakie; CairoMakie.activate!()
using StaticArrays
using VertexModel
using LinearAlgebra
using SparseArrays
using Random
using Colors 
using JLD2
using Dates
using FromFile
using InvertedIndices
using LaTeXStrings
using Printf
using CircularArrays
using StatsBase
using DataFrames
using CSV
@from "$(srcdir("AblateCells.jl"))" using AblateCells
@from "$(srcdir("Stresses.jl"))" using Stresses

include(projectdir("notebooks", "forDisplacementPaper", "setupScript.jl"))  

df = DataFrame(CSV.File(datadir("displacementFields", dateString, "fittingParamsAblationReduced2.csv")))

fig = Figure(size=(1000,700), fontsize=18)
axes = Axis[]
parameterLetters = [L"a", L"b", L"d", L"e"]
individualLetters = string.(Char.(UInt8.(collect(97:97+26-1))))
subfigureLabels = [L"(%$(i))" for i in individualLetters]

for (i,p) in enumerate([1, 2])#, 4, 5])

    # ζᵢ vs param a, b, d, e
    push!(axes, Axis(fig[1, i]))
    scatter!(axes[end], df[!,:ζᵢ], df[!,p+1])#, color=colours)
    axes[end].xlabel = L"\zeta_i"
    axes[end].ylabel = parameterLetters[i]
    Label(fig[2, i, Bottom()], popfirst!(subfigureLabels))

    # Peff vs param a, b, d, e
    push!(axes, Axis(fig[3, i]))
    scatter!(axes[end], df[!,:Peff], df[!,p+1])#, color=colours)
    axes[end].xlabel = L"P_{eff,i}"
    axes[end].ylabel = parameterLetters[i]
    Label(fig[4, i, Bottom()], popfirst!(subfigureLabels))

end

# for a=6:15
#     ylims!(axes[a], (0.0,2.0))
# end
    
parameterLetters = [L"c"]#, L"e"]
push!(axes, Axis(fig[1, 3]))
# divθ vs param c
scatter!(axes[end], df[!,:divθ], df[!, :c])#, color=colours)
axes[end].xlabel = L"Cell\ short\ axis\ orientation"
axes[end].ylabel = L"c"
Label(fig[2, 3, Bottom()], popfirst!(subfigureLabels))
# d vs e
push!(axes, Axis(fig[3, 3]))
scatter!(axes[end], df[!,:d], df[!, :e])#, color=colours)
axes[end].xlabel = L"d"
axes[end].ylabel = L"e"
Label(fig[4, 3, Bottom()], popfirst!(subfigureLabels))

rowsize!(fig.layout, 1, Relative(0.49))
rowsize!(fig.layout, 2, Relative(0.01))
rowsize!(fig.layout, 1, Relative(0.49))
rowsize!(fig.layout, 4, Relative(0.01))

resize_to_layout!(fig)
display(fig)

dateStringOut = "$(Dates.format(Dates.now(),"yy-mm-dd-HH-MM-SS"))"
save(datadir("displacementFields", dateString, "Figure3_$(dateStringOut).pdf"), fig)




# # Resize axis panel
# axwidth, axheight = widths(axes[1].scene.viewport[])
# for ax in axes
#     ax.width = axwidth
#     ax.height = axheight
# end
