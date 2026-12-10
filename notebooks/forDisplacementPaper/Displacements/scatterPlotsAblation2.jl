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

fig = Figure(size=(1000,500), fontsize=18)
axes = Axis[]
parameterLetters = [L"a", L"b", L"d", L"e"]

for (i,p) in enumerate([1, 2])#, 4, 5])

    # ζᵢ vs param a, b, d, e
    push!(axes, Axis(fig[1, i]))
    scatter!(axes[end], df[!,:ζᵢ], df[!,p+1])#, color=colours)
    axes[end].xlabel = L"\zeta_i"
    axes[end].ylabel = parameterLetters[i]

    # Peff vs param a, b, d, e
    push!(axes, Axis(fig[2, i]))
    scatter!(axes[end], df[!,:Peff], df[!,p+1])#, color=colours)
    axes[end].xlabel = L"P_{eff,i}"
    axes[end].ylabel = parameterLetters[i]

    # # Distance from periphery vs param a, b, d, e
    # push!(axes, Axis(fig[i, 3]))
    # scatter!(axes[end], df[!,:r], df[!,p+1])#, color=colours)
    # axes[end].xlabel = L"Distance\ from\ periphery"
    # axes[end].ylabel = parameterLetters[i]

    # # Cell area vs param a, b, d, e
    # push!(axes, Axis(fig[i, 4]))
    # scatter!(axes[end], df[!, :Aᵢ], df[!,p+1])#, color=colours)
    # axes[end].xlabel = L"Cell\ area"
    # axes[end].ylabel = parameterLetters[i]

    # # Cell perimeter vs param a, b, d, e
    # push!(axes, Axis(fig[i, 5]))
    # scatter!(axes[end], df[!, :Lᵢ]./sqrt.(df[!, :Aᵢ]), df[!,p+1])#, color=colours)
    # axes[end].xlabel = L"L_i / \sqrt A_i"
    # axes[end].ylabel = parameterLetters[i]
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
# d vs e
push!(axes, Axis(fig[2, 3]))
scatter!(axes[end], df[!,:d], df[!, :e])#, color=colours)
axes[end].xlabel = L"d"
axes[end].ylabel = L"e"

# push!(axes, Axis(fig[5, 1]))
# scatter!(axes[end], df[!,:c], df[!, :e], color=colours)
# axes[end].xlabel = L"c"
# axes[end].ylabel = L"e"


# # Resize axis panel
# axwidth, axheight = widths(axes[1].scene.viewport[])
# for ax in axes
#     ax.width = axwidth
#     ax.height = axheight
# end

# colsize!(fig.layout, 1, Aspect(1, 1.0))
# colsize!(fig.layout, 2, Aspect(1, 1.0))
# colsize!(fig.layout, 3, Aspect(1, 1.0))
# colsize!(fig.layout, 4, Aspect(1, 1.0))
# colsize!(fig.layout, 5, Aspect(1, 1.0))

resize_to_layout!(fig)
display(fig)

# dateStringOut = "$(Dates.format(Dates.now(),"yy-mm-dd-HH-MM-SS"))"
save(datadir("displacementFields", dateString, "fittingScatterPlots2.pdf"), fig)

