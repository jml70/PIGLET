%% splinebasis
function basis = splinebasis(obj, x, derivative)
    % Bn_r = splinebasis(obj, x, derivative)
    % evaluate spline basis functions using spcol
    %
    % Input:
    %   x               (1,n_x)     query points
    %   derivative      (1,1)       derivative order (=0)
    %
    % Output:
    %   basis           (n_x, n_knots-k) 
    %       <derivative>^th derivative of spline basis functions 
    arguments
        obj         (1,1) ChannelGP
        x           (1,:) double
        derivative  (1,1) {mustBeNonnegative,mustBeInteger} = 0
    end
    n_x         = size(x,2);
    k           = obj.splineorder+1;
    assert(derivative <= obj.splineorder,'derivative order must be <= spline order');

    %% check: is x empty?
    if isempty(x)
        basis   = zeros(0, obj.n_knots-k);
        return;
    end

    %% get spline interpolant
    try
        % try using fastspcol if it is available
        basis = fastspcol(knt2brk(obj.knots), k, x(1,:), derivative)';
    catch
        % fallback, use spcol
        % sort values in unique, strict ascending order
        [xd_sorted,~,ic] = unique(x(1,:), 'sorted');
        if derivative == 0
            % evaluate basis function at x(d,:)
            basis   = spcol(obj.knots, k, xd_sorted, 'sparse', 'noderiv');
        else
            % evaluate m^th derivative of basis function
            stride  = derivative + 1;
            basis   = spcol(obj.knots, k, brk2knt(xd_sorted,stride), 'sparse');% return sparse format
            basis   = basis(stride:stride:end, :);
        end
        % map back to original input ordering
        % the following does
        %   Bm_ij       = Bm_ij(ic, :);
        % but 5x faster!
        n_unique_x  = length(xd_sorted);
        P           = sparse(1:n_x, ic, ones(n_x,1), n_x, n_unique_x);
        %basis   = basis(ic, :);
        basis       = P * basis;
    end
end
