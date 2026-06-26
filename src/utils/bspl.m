function [B0, B1, B2, B3] = bspl(knots, x)
    % [B0, B1, B2, B3] = bspl(knots, x)
    %
    % Evaluate the cubic B-spline basis functions and their first three derivatives at the points x.
    %
    % Inputs:
    %   knots   (1,N) double   - knot vector
    %   x       (1,M) double   - evaluation points
    %
    % Outputs:
    %   B0      (M,N) double   - values of the basis functions at x
    %   B1      (M,N) double   - values of the first derivatives at x
    %   B2      (M,N) double   - values of the second derivatives at x
    %   B3      (M,N) double   - values of the third derivatives at x
    arguments
        knots   (1,:) double
        x       (1,:) double
    end

    % sort values in unique, strict ascending order
    [xd_sorted,~,ic]= unique(x(1,:), 'sorted');
    basis           = spcol(knots, 4, brk2knt(xd_sorted,4), 'sparse');% return sparse format
    B0              = basis(1:4:end, :);
    B1              = basis(2:4:end, :);
    B2              = basis(3:4:end, :);
    B3              = basis(4:4:end, :);
    % map back to original input ordering
    B0              = B0(ic,:);
    B1              = B1(ic,:);
    B2              = B2(ic,:);
    B3              = B3(ic,:);
end
