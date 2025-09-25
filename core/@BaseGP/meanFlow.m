function Ubar = meanFlow(obj, pos)
    % meanFlow
    % 
    % evaluate the mean velocity at the specified positions
    % base class behaviour: assume mean flow is zero
    %
    % Input:
    %   pos     (3,n_pos) spatial coordinates at which to evaluate mean flow
    %
    arguments
        obj     (1,1)   BaseGP
        pos     (:,:)   double
    end
    % return zero mean flow
    % (override in subclass to provide non-trivial behaviour)
    Ubar = zeros(obj.spatialDimension, size(pos,2));
end