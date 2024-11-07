"""
Returns grid indices such that the left corner is left free and there are 3 columns.
"""
function gridindices(nelements)
    ncolumns = 3
    indices = []
    # Calculate the number of full rows and the remaining elements.
    nrows_full, rem_elements = divrem(nelements, ncolumns)

    # Fill full rows first.
    for row in 1:nrows_full
        for col in 1:ncolumns
            push!(indices, (row, col))
        end
    end

    # Fill last row with remaining elements.
    row_last = nrows_full + 1
    for col in (1 + max(0, ncolumns - rem_elements)):ncolumns
        push!(indices, (row_last, col))
    end

    return indices
end

function set_mytheme!()
    # https://github.com/MakieOrg/AlgebraOfGraphics.jl/issues/245
    set_aog_theme!()
    update_theme!(theme_latexfonts())
    update_theme!(
        Theme(;
            Axis=(;
                xticklabelfont=:regular,
                yticklabelfont=:regular,
                titlefont=:bold,
                xlabelfont=:bold,
                ylabelfont=:bold,
            ),
            Legend=(; labelfont=:regular, titlefont=:bold),
            Colorbar=(; labelfont=:regular, ticklabelfont=:regular),
        ),
    )
    return update_theme!(;
        size=(600, 400),
        figure_padding=0,
        # palette=(; colors=:seaborn_colorblind),
        # https://docs.makie.org/stable/explanations/figure#Matching-figure-and-font-sizes-to-documents
        pt_per_unit=1,
        fontsize=12,
    )
end
