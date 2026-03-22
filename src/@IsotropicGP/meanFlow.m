function Ubar = meanFlow(obj, pos)
    % meanFlow
    % 
    % evaluate the mean velocity at the specified positions
    %
    % Input:
    %   pos     (3,n_pos) spatial coordinates at which to evaluate mean flow
    %
    arguments
        obj     (1,1)   IsotropicGP
        pos     (:,:)   double
    end

    if isempty(obj.U_mean)
        % return zero mean flow
        Ubar = zeros(obj.spatialDimension, size(pos,2));
        return
    end

    % otherwise, interpolate mean flow from grid
    Ubar = zeros(obj.spatialDimension, size(pos,2));
    for i = 1:obj.spatialDimension
        Ubar(i,:) = interpn(obj.x1vec, obj.x2vec, obj.x3vec, ...
            obj.U_mean(:,:,:,i), ...
            pos(1,:), pos(2,:), pos(3,:), ...
            'spline');% spline supports extrapolation
    end
end