import geopy.distance as distance

# get our bounding box to search latitude and longitude coordinates
def get_bounding_box(latitude, longitude, meter_buffer=50000):
    """
    Given a latitude, longitude, and buffer in meters, returns a bounding
    box around the point with the buffer on the left, right, top, and bottom.

    Returns a list of [minx, miny, maxx, maxy]
    """
    distance_search = distance.distance(meters=meter_buffer)

    # calculate the lat/long bounds based on ground distance
    # bearings are cardinal directions to move (south, west, north, and east)
    min_lat = distance_search.destination((latitude, longitude), bearing=180)[0]
    min_lon = distance_search.destination((latitude, longitude), bearing=270)[1]
    max_lat = distance_search.destination((latitude, longitude), bearing=0)[0]
    max_lon = distance_search.destination((latitude, longitude), bearing=90)[1]

    return [min_lon, min_lat, max_lon, max_lat]

def get_bbox_center(bbox):
    """
    Calculate the center point of a bounding box
    bbox format: [min_lat, min_lon, max_lat, max_lon]
    """
    center_lon = round((bbox[0] + bbox[2]) / 2, 2)
    center_lat = round((bbox[1] + bbox[3]) / 2, 2)
    return center_lat, center_lon

if __name__ == "__main__":
    latitude = 27.495
    longitude = -82.855
    print(get_bounding_box(latitude, longitude))